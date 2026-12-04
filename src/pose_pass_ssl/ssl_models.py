"""Self-supervised partial-observation defender-belief & relational pass-lane models."""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .skillcorner_io import MatchMeta, PeriodTrack, TRACK_FPS
from .visibility_and_pose import (
    HeadingMode,
    K_OPP,
    K_TM,
    SEQ_STEPS,
    build_causal_memory_snapshot,
    point_to_segment_dist,
)

HORIZON_FRAMES = (4, 10, 20)     # +0.4s, +1.0s, +2.0s at 10Hz
HORIZON_SECONDS = (0.4, 1.0, 2.0)
LANE_OCC_RADIUS_M = 1.5
QUERY_DIM = 14
RELATIONAL_OUT_DIM = 7


def build_teammate_query_features(snap: dict, target_xy: np.ndarray, target_vel: np.ndarray,
                                  target_vis: bool, target_age_s: float) -> tuple[np.ndarray, float, float]:
    """Build 14-dim strictly causal query descriptor for ego -> target lane at cutoff.

    Also returns (perceived_lane_clearance_m, perceived_receiver_opp_dist_m) computed strictly
    from known opponent last_xy in causal memory.
    """
    ego_pos = snap["ego_pos"]
    ego_vel = snap["ego_vel"]
    rel = target_xy - ego_pos
    dist = float(math.hypot(float(rel[0]), float(rel[1])))
    angle = math.atan2(float(rel[1]), float(rel[0])) if dist > 1e-4 else 0.0

    opp_order = snap["opp_order"]
    if len(opp_order) > 0:
        opp_xy = snap["last_xy"][opp_order]
        lane_dists, _ = point_to_segment_dist(opp_xy, ego_pos, target_xy)
        clr_now = float(np.min(lane_dists))
        rec_dists = np.linalg.norm(opp_xy - target_xy[None, :], axis=-1)
        press_now = float(np.min(rec_dists))
    else:
        clr_now = 20.0
        press_now = 20.0

    ball_z = float(snap["ball_now"][2]) if snap["ball_known"] else 0.0
    ego_spd = float(math.hypot(float(ego_vel[0]), float(ego_vel[1])))

    q = np.array(
        [
            np.clip(rel[0] / 30.0, -3.5, 3.5),
            np.clip(rel[1] / 30.0, -2.5, 2.5),
            target_vel[0] / 10.0,
            target_vel[1] / 10.0,
            1.0 if target_vis else 0.0,
            min(float(target_age_s) / 5.0, 3.0),
            min(dist / 40.0, 3.0),
            math.cos(angle),
            math.sin(angle),
            min(clr_now, 20.0) / 15.0,
            min(press_now, 20.0) / 15.0,
            np.clip(ball_z / 5.0, -0.5, 3.0),
            ego_spd / 10.0,
            target_xy[0] / 52.5,
        ],
        dtype=np.float32,
    )
    return q, clr_now, press_now


def sample_ordinary_ssl_windows(
    meta: MatchMeta,
    periods: dict[int, PeriodTrack],
    mode: HeadingMode = "movement_causal",
    stride_frames: int = 20,
    actors_per_tick: int = 3,
    seed: int = 20261203,
) -> dict[str, np.ndarray]:
    """Extract annotation-blind ordinary live-play windows + future geometric SSL targets."""
    rng = np.random.default_rng(seed + meta.match_id)
    seqs = []
    opp_res_targets = []
    opp_res_masks = []
    tm_queries = []
    lane_occ_targets = []
    lane_clr_deltas = []
    tm_press_deltas = []
    tm_masks = []
    period_tags = []

    max_h = max(HORIZON_FRAMES)
    for p_num, pt in sorted(periods.items()):
        # Start after 6.0s history (60 frames), end with 2.0s future room (20 frames)
        for fi in range(60, pt.n_frames - max_h, stride_frames):
            if not np.isfinite(pt.ball_xyz[fi, :2]).all():
                continue
            # Active outfield players present at fi
            present_outfield = np.flatnonzero(
                np.isfinite(pt.xy[:, fi, 0]) & (~meta.is_gk)
            )
            if len(present_outfield) < 6:
                continue
            chosen = rng.choice(
                present_outfield,
                size=min(actors_per_tick, len(present_outfield)),
                replace=False,
            )
            for actor_idx in chosen:
                actor_idx = int(actor_idx)
                snap = build_causal_memory_snapshot(meta, pt, actor_idx, fi, mode=mode)
                if len(snap["opp_order"]) < 2 or len(snap["tm_order"]) < 1:
                    continue

                sign = snap["attack_sign"]
                actor_team = int(meta.team_ids[actor_idx])

                # Target Family 1: K_OPP=6 future residual displacements over last-seen CV
                o_targ = np.zeros((K_OPP, 3, 2), dtype=np.float32)
                o_mask = np.zeros((K_OPP, 3), dtype=np.float32)
                for k_i, opp_idx in enumerate(snap["opp_order"]):
                    l_xy = snap["last_xy"][opp_idx]
                    l_vel = snap["last_vel"][opp_idx]
                    age_s = float(snap["age_s_now"][opp_idx])
                    for h_i, (hf, hs) in enumerate(zip(HORIZON_FRAMES, HORIZON_SECONDS)):
                        true_raw = pt.xy[opp_idx, fi + hf]
                        if np.isfinite(true_raw).all():
                            true_rot = true_raw.astype(np.float32) * float(sign)
                            cv_xy = l_xy + l_vel * (age_s + hs)
                            cv_xy[0] = np.clip(cv_xy[0], -54.0, 54.0)
                            cv_xy[1] = np.clip(cv_xy[1], -35.0, 35.0)
                            o_targ[k_i, h_i] = np.clip((true_rot - cv_xy) / 10.0, -4.0, 4.0)
                            o_mask[k_i, h_i] = 1.0

                # Target Family 2: K_TM=4 candidate teammate lane & pressure targets
                q_arr = np.zeros((K_TM, QUERY_DIM), dtype=np.float32)
                occ_arr = np.zeros((K_TM, 2), dtype=np.float32)
                clr_arr = np.zeros((K_TM, 2), dtype=np.float32)
                prs_arr = np.zeros((K_TM, 3), dtype=np.float32)
                t_msk = np.zeros((K_TM, 3), dtype=np.float32)

                all_opp_mask = meta.team_ids != actor_team
                ego_pos = snap["ego_pos"]

                for m_i, tm_idx in enumerate(snap["tm_order"]):
                    q_vec, clr_now, press_now = build_teammate_query_features(
                        snap,
                        snap["last_xy"][tm_idx],
                        snap["last_vel"][tm_idx],
                        bool(snap["vis_now"][tm_idx]),
                        float(snap["age_s_now"][tm_idx]),
                    )
                    q_arr[m_i] = q_vec
                    for h_i, hf in enumerate(HORIZON_FRAMES):
                        tm_true_raw = pt.xy[tm_idx, fi + hf]
                        if not np.isfinite(tm_true_raw).all():
                            continue
                        tm_true = tm_true_raw.astype(np.float32) * float(sign)
                        opp_true_raw = pt.xy[:, fi + hf]
                        valid_opp = np.flatnonzero(all_opp_mask & np.isfinite(opp_true_raw[:, 0]))
                        if len(valid_opp) == 0:
                            continue
                        opp_true = opp_true_raw[valid_opp].astype(np.float32) * float(sign)
                        t_msk[m_i, h_i] = 1.0

                        rec_d = float(np.min(np.linalg.norm(opp_true - tm_true[None, :], axis=-1)))
                        prs_arr[m_i, h_i] = (min(rec_d, 20.0) - min(press_now, 20.0)) / 10.0

                        if h_i < 2:  # +0.4s and +1.0s pass-lane occupancy & clearance delta
                            l_dists, _ = point_to_segment_dist(opp_true, ego_pos, tm_true)
                            min_ld = float(np.min(l_dists))
                            occ_arr[m_i, h_i] = 1.0 if min_ld <= LANE_OCC_RADIUS_M else 0.0
                            clr_arr[m_i, h_i] = (min(min_ld, 20.0) - min(clr_now, 20.0)) / 10.0

                if o_mask.sum() == 0 or t_msk.sum() == 0:
                    continue

                seqs.append(snap["seq_feat"])
                opp_res_targets.append(o_targ)
                opp_res_masks.append(o_mask)
                tm_queries.append(q_arr)
                lane_occ_targets.append(occ_arr)
                lane_clr_deltas.append(clr_arr)
                tm_press_deltas.append(prs_arr)
                tm_masks.append(t_msk)
                period_tags.append(p_num)

    return {
        "seq": np.stack(seqs).astype(np.float32),
        "opp_res_target": np.stack(opp_res_targets).astype(np.float32),
        "opp_res_mask": np.stack(opp_res_masks).astype(np.float32),
        "tm_query": np.stack(tm_queries).astype(np.float32),
        "lane_occ_target": np.stack(lane_occ_targets).astype(np.float32),
        "lane_clr_delta": np.stack(lane_clr_deltas).astype(np.float32),
        "tm_press_delta": np.stack(tm_press_deltas).astype(np.float32),
        "tm_mask": np.stack(tm_masks).astype(np.float32),
        "period": np.array(period_tags, dtype=np.int8),
    }


class CausalBeliefSSLNet(nn.Module):
    """Compact causal GRU + temporal attention encoder with opponent-belief & target-lane heads."""

    def __init__(self, in_dim: int = 88, hidden_dim: int = 128, query_dim: int = QUERY_DIM):
        super().__init__()
        self.in_norm = nn.LayerNorm(in_dim)
        self.gru = nn.GRU(
            input_size=in_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.10,
        )
        self.attn_score = nn.Linear(hidden_dim, 1)
        self.ctx_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        # Opponent belief residual head: K_OPP * 3 horizons * (dx, dy, log_unc)
        self.opp_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, K_OPP * 3 * 3),
        )
        # Queryable relational lane & pressure head: (z_ctx + query_dim) -> 7 semantic forecasts
        self.lane_head = nn.Sequential(
            nn.Linear(hidden_dim + query_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, RELATIONAL_OUT_DIM),
        )
        # Compact 8-dim bottleneck projection for downstream hybrid probing
        self. bottleneck = nn.Linear(hidden_dim, 8)

    def encode_context(self, seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.in_norm(seq)
        out, _ = self.gru(x)                       # [B, T, H]
        last_h = out[:, -1, :]                     # [B, H]
        weights = torch.softmax(self.attn_score(out), dim=1)  # [B, T, 1]
        pooled = torch.sum(out * weights, dim=1)   # [B, H]
        z = self.ctx_proj(torch.cat([last_h, pooled], dim=-1))  # [B, H]
        opp_raw = self.opp_head(z).view(-1, K_OPP, 3, 3)
        opp_res = opp_raw[..., :2]
        opp_log_unc = torch.clamp(opp_raw[..., 2], -2.5, 2.5)
        z_compact = torch.tanh(self.bottleneck(z))
        return z, opp_res, opp_log_unc, z_compact

    def query_lanes(self, z: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
        """queries: [B, M, QUERY_DIM] or [B, QUERY_DIM]."""
        if queries.ndim == 2:
            inp = torch.cat([z, queries], dim=-1)
            return self.lane_head(inp)
        M = queries.shape[1]
        z_exp = z.unsqueeze(1).expand(-1, M, -1)
        inp = torch.cat([z_exp, queries], dim=-1)
        return self.lane_head(inp)


def compute_ssl_loss(
    model: CausalBeliefSSLNet,
    batch: dict[str, torch.Tensor],
    arm: str,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute matched self-supervised loss for `ssl_relational_lane`, `ssl_position_only`, or `ssl_shuffled_falsification`."""
    z, opp_res, opp_log_unc, _ = model.encode_context(batch["seq"])

    # Heteroscedastic SmoothL1 position residual loss on K_OPP opponents
    err = F.smooth_l1_loss(opp_res, batch["opp_res_target"], reduction="none").sum(dim=-1)  # [B, K, 3]
    inv_s = torch.exp(-opp_log_unc)
    pos_term = (err * inv_s + 0.5 * opp_log_unc) * batch["opp_res_mask"]
    denom_pos = torch.clamp(batch["opp_res_mask"].sum(), min=1.0)
    loss_pos = pos_term.sum() / denom_pos

    if arm == "ssl_position_only":
        return loss_pos, {"total": float(loss_pos.item()), "pos": float(loss_pos.item()), "rel": 0.0}

    rel_pred = model.query_lanes(z, batch["tm_query"])  # [B, K_TM, 7]
    occ_logits = rel_pred[..., 0:2]
    clr_pred = rel_pred[..., 2:4]
    prs_pred = rel_pred[..., 4:7]

    mask_2h = batch["tm_mask"][..., :2]
    denom_2h = torch.clamp(mask_2h.sum(), min=1.0)
    denom_3h = torch.clamp(batch["tm_mask"].sum(), min=1.0)

    # Positive class weight ~3.0 for 1.5m corridor occupancy
    pos_w = torch.tensor(3.0, device=occ_logits.device)
    bce = F.binary_cross_entropy_with_logits(
        occ_logits, batch["lane_occ_target"], pos_weight=pos_w, reduction="none"
    )
    loss_occ = (bce * mask_2h).sum() / denom_2h
    loss_clr = (F.smooth_l1_loss(clr_pred, batch["lane_clr_delta"], reduction="none") * mask_2h).sum() / denom_2h
    loss_prs = (F.smooth_l1_loss(prs_pred, batch["tm_press_delta"], reduction="none") * batch["tm_mask"]).sum() / denom_3h

    loss_rel = 0.6 * loss_occ + 1.0 * loss_clr + 0.8 * loss_prs
    total = loss_pos + loss_rel
    return total, {
        "total": float(total.item()),
        "pos": float(loss_pos.item()),
        "rel": float(loss_rel.item()),
    }


def permute_targets_within_blocks(data: dict[str, np.ndarray], seed: int) -> dict[str, np.ndarray]:
    """Permute future SSL targets within match-period shards while preserving marginal target distribution."""
    rng = np.random.default_rng(seed)
    n = len(data["seq"])
    perm = rng.permutation(n)
    out = dict(data)
    for k in ("opp_res_target", "opp_res_mask", "lane_occ_target", "lane_clr_delta", "tm_press_delta", "tm_mask"):
        out[k] = data[k][perm].copy()
    return out


def train_ssl_model(
    train_data: dict[str, np.ndarray],
    val_data: dict[str, np.ndarray] | None,
    arm: str,
    seed: int,
    epochs: int = 16,
    batch_size: int = 256,
    lr: float = 1.5e-3,
) -> tuple[CausalBeliefSSLNet, dict]:
    """Deterministic CPU training with matched update counts across SSL arms."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = CausalBeliefSSLNet()

    if arm == "random_encoder":
        model.eval()
        return model, {"arm": arm, "seed": seed, "epochs": 0, "optimizer_updates": 0, "best_val_loss": None}

    use_train = (
        permute_targets_within_blocks(train_data, seed + 991)
        if arm == "ssl_shuffled_falsification"
        else train_data
    )
    n_train = len(use_train["seq"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    total_steps = max(1, epochs * math.ceil(n_train / batch_size))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-4)

    rng = np.random.default_rng(seed + 17)
    best_val = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_epoch = 0
    updates = 0
    history = []

    tensors_train = {
        k: torch.from_numpy(use_train[k])
        for k in ("seq", "opp_res_target", "opp_res_mask", "tm_query", "lane_occ_target", "lane_clr_delta", "tm_press_delta", "tm_mask")
    }
    tensors_val = (
        {
            k: torch.from_numpy(val_data[k])
            for k in ("seq", "opp_res_target", "opp_res_mask", "tm_query", "lane_occ_target", "lane_clr_delta", "tm_press_delta", "tm_mask")
        }
        if val_data is not None and arm != "ssl_shuffled_falsification"
        else None
    )

    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(n_train)
        ep_loss_sum = 0.0
        ep_batches = 0
        for start in range(0, n_train, batch_size):
            idx = order[start : start + batch_size]
            batch = {k: v[idx] for k, v in tensors_train.items()}
            optimizer.zero_grad(set_to_none=True)
            loss, _ = compute_ssl_loss(model, batch, arm=arm)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()
            updates += 1
            ep_loss_sum += float(loss.item())
            ep_batches += 1

        train_loss = ep_loss_sum / max(1, ep_batches)
        val_loss = None
        if tensors_val is not None:
            model.eval()
            with torch.no_grad():
                n_val = len(val_data["seq"])
                v_sum, v_cnt = 0.0, 0
                for start in range(0, n_val, 512):
                    vb = {k: v[start : start + 512] for k, v in tensors_val.items()}
                    vl, _ = compute_ssl_loss(model, vb, arm=arm)
                    v_sum += float(vl.item())
                    v_cnt += 1
                val_loss = v_sum / max(1, v_cnt)
                if val_loss < best_val:
                    best_val = val_loss
                    best_epoch = ep
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        history.append({"epoch": ep, "train_loss": round(train_loss, 5), "val_loss": round(val_loss, 5) if val_loss is not None else None})

    model.load_state_dict(best_state)
    model.eval()
    return model, {
        "arm": arm,
        "seed": seed,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "optimizer_updates": updates,
        "best_val_loss": best_val if math.isfinite(best_val) else None,
        "history": history,
    }


@torch.no_grad()
def extract_ssl_forecast_features(
    model: CausalBeliefSSLNet,
    seqs: np.ndarray,                 # [N, 30, 88]
    queries: np.ndarray,              # [N, 14]
    ego_pos: np.ndarray,              # [N, 2]
    target_pos: np.ndarray,           # [N, 2]
    target_vel: np.ndarray,           # [N, 2]
    opp_cv_04: np.ndarray,            # [N, K_OPP, 2]
    opp_cv_10: np.ndarray,            # [N, K_OPP, 2]
    opp_valid: np.ndarray,            # [N, K_OPP] bool
    include_relational_head: bool,
) -> np.ndarray:
    """Compute geometric SSL-decoded defender clearance features + semantic relational vector.

    For `ssl_position_only` (`include_relational_head=False`), uses ONLY the decoded K_OPP
    position residuals + bottleneck state (zero untrained lane_head noise!).
    For `ssl_relational_lane` / `ssl_shuffled_falsification` / `random_encoder`, includes
    both the decoded opponent-residual clearances and the 7-dim relational head outputs.
    """
    model.eval()
    n = len(seqs)
    out_chunks = []
    for start in range(0, n, 512):
        end = min(n, start + 512)
        s_t = torch.from_numpy(seqs[start:end])
        q_t = torch.from_numpy(queries[start:end])
        z, opp_res, opp_unc, z_comp = model.encode_context(s_t)
        res_np = opp_res.cpu().numpy() * 10.0     # [b, K_OPP, 3, 2] in metres
        unc_np = np.exp(0.5 * opp_unc.cpu().numpy())  # [b, K_OPP, 3]
        zc_np = z_comp.cpu().numpy()              # [b, 8]
        rel_np = model.query_lanes(z, q_t).cpu().numpy()  # [b, 7]

        b = end - start
        geom_feats = np.zeros((b, 8), dtype=np.float32)
        for i in range(b):
            gi = start + i
            v_mask = opp_valid[gi]
            if np.any(v_mask):
                p04 = opp_cv_04[gi, v_mask] + res_np[i, v_mask, 0]
                p10 = opp_cv_10[gi, v_mask] + res_np[i, v_mask, 1]
                t04 = target_pos[gi] + target_vel[gi] * 0.4
                t10 = target_pos[gi] + target_vel[gi] * 1.0
                d_lane_04, _ = point_to_segment_dist(p04, ego_pos[gi], t04)
                d_lane_10, _ = point_to_segment_dist(p10, ego_pos[gi], t10)
                d_rec_04 = np.linalg.norm(p04 - t04[None, :], axis=-1)
                d_rec_10 = np.linalg.norm(p10 - t10[None, :], axis=-1)
                k_min04 = int(np.argmin(d_lane_04))
                k_min10 = int(np.argmin(d_lane_10))
                geom_feats[i, 0] = min(float(d_lane_04[k_min04]), 25.0)
                geom_feats[i, 1] = min(float(d_lane_10[k_min10]), 25.0)
                geom_feats[i, 2] = min(float(np.min(d_rec_04)), 25.0)
                geom_feats[i, 3] = min(float(np.min(d_rec_10)), 25.0)
                geom_feats[i, 4] = float(np.sum(d_lane_04 <= 2.0))
                geom_feats[i, 5] = float(np.sum(d_lane_10 <= 2.5))
                geom_feats[i, 6] = float(unc_np[i, v_mask, 0][k_min04])
                geom_feats[i, 7] = float(unc_np[i, v_mask, 1][k_min10])
            else:
                geom_feats[i, :4] = 25.0

        if include_relational_head:
            # Sigmoid on the two occupancy logits for calibrated scale + deltas
            rel_proc = rel_np.copy()
            rel_proc[:, 0:2] = 1.0 / (1.0 + np.exp(-np.clip(rel_proc[:, 0:2], -15.0, 15.0)))
            chunk = np.concatenate([geom_feats, rel_proc, zc_np], axis=-1)  # 8 + 7 + 8 = 23 dims
        else:
            chunk = np.concatenate([geom_feats, zc_np], axis=-1)           # 8 + 8 = 16 dims
        out_chunks.append(chunk.astype(np.float32))

    return np.concatenate(out_chunks, axis=0)
