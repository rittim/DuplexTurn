"""Pure-NumPy core primitives for DuplexTurn (zero PyTorch dependency).

Shared by the CPU ONNX runtime (`duplexturn.nano`), the streaming ring-buffer detector
(`duplexturn.streaming`), and the PyTorch GPU models (`duplexturn.model`).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

SR = 16000
WINDOW_S = 8.0
WIN = int(WINDOW_S * SR)
FUTURE_BINS = ((0.0, 0.2), (0.2, 0.6), (0.6, 1.2), (1.2, 2.0))
EOU_CLASSES = ("COMPLETE", "INCOMPLETE_HOLD", "FILLER_HESITATION")
BARGEIN_CLASSES = ("NO_USER", "BACKCHANNEL", "TRUE_INTERRUPT")

_STATES = np.arange(256, dtype=np.int64)
VAP_BIT_TABLE = np.stack([((_STATES >> b) & 1).astype(np.float32) for b in range(8)], axis=1)
_SELF_NOW = (_STATES & 0b0001) != 0
_SELF_600 = (_STATES & 0b0011) != 0
_OTHER_NOW = (_STATES & 0b0001_0000) != 0
_OTHER_600 = (_STATES & 0b0011_0000) != 0
VAP_SHIFT_200_MASK = ((~_SELF_NOW) & _OTHER_600).astype(np.float32)
VAP_HOLD_200_MASK = (_SELF_600 & (~_OTHER_NOW)).astype(np.float32)
VAP_OVERLAP_200_MASK = (_SELF_NOW & _OTHER_NOW).astype(np.float32)


def norm_line(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w' ]+", " ", str(s).lower())).strip()


def decode_vap(vap_probs: np.ndarray) -> dict[str, np.ndarray]:
    p = np.asarray(vap_probs, dtype=np.float32)
    marginals = p @ VAP_BIT_TABLE
    p_shift_raw = p @ VAP_SHIFT_200_MASK
    p_hold_raw = p @ VAP_HOLD_200_MASK
    p_shift_rel = p_shift_raw / np.clip(p_shift_raw + p_hold_raw, 1e-6, None)
    return {
        "p_self_bins": marginals[..., :4],
        "p_other_bins": marginals[..., 4:],
        "p_shift_200ms": p_shift_rel,
        "p_overlap_200ms": p @ VAP_OVERLAP_200_MASK,
    }


@dataclass
class TurnPrediction:
    action: str
    p_complete: float
    p_incomplete_hold: float
    p_filler_hesitation: float
    p_no_user: float
    p_backchannel: float
    p_true_interrupt: float
    p_shift_200ms: float | None
    p_overlap_200ms: float | None
    p_self_bins: list[float]
    p_other_bins: list[float]
    latency_ms: float = 0.0

    def to_dict(self) -> dict:
        return self.__dict__.copy()


class TwoStageTrigger:
    """Rule-based two-stage action trigger: PREFILL at >= 0.65, COMMIT at >= 0.88 (0.95 while
    FILLER >= 0.45), CANCEL_PREFILL at <= 0.35, and duplex BACKCHANNEL / BARGE_IN gating while
    agent_speaking=True (with a default 320 ms start-of-stream warm-up gate and 3-tick + INT > BC confirmation)."""

    def __init__(
        self,
        prefill_thr: float = 0.65,
        commit_thr: float = 0.88,
        cancel_thr: float = 0.35,
        filler_extend_thr: float = 0.45,
        interrupt_thr: float = 0.75,
        backchannel_thr: float = 0.50,
        bargein_confirm_ticks: int = 3,
        bargein_confirm_ms: float | None = None,
        bargein_warmup_ms: float = 320.0,
        require_int_gt_bc: bool = True,
        tick_ms: float = 40.0,
    ):
        self.prefill_thr = prefill_thr
        self.commit_thr = commit_thr
        self.cancel_thr = cancel_thr
        self.filler_extend_thr = filler_extend_thr
        self.interrupt_thr = interrupt_thr
        self.backchannel_thr = backchannel_thr
        self.bargein_confirm_ticks = max(1, int(bargein_confirm_ticks))
        self.bargein_confirm_ms = float(bargein_confirm_ms) if bargein_confirm_ms is not None else None
        self.bargein_warmup_ms = max(0.0, float(bargein_warmup_ms))
        self.require_int_gt_bc = bool(require_int_gt_bc)
        self.tick_ms = max(1.0, float(tick_ms))
        self.prefill_fired = False
        self.committed = False
        self._bargein_streak = 0
        self._agent_elapsed_ms = 0.0

    def reset(self) -> None:
        self.prefill_fired = False
        self.committed = False
        self._bargein_streak = 0
        self._agent_elapsed_ms = 0.0

    def step(
        self,
        eou_probs: np.ndarray,
        bargein_probs: np.ndarray,
        vap_probs: np.ndarray | None,
        agent_speaking: bool = False,
        has_user_speech: bool = True,
        latency_ms: float = 0.0,
        tick_ms: float | None = None,
        agent_elapsed_ms: float | None = None,
    ) -> TurnPrediction:
        p_comp, p_hold, p_fill = float(eou_probs[0]), float(eou_probs[1]), float(eou_probs[2])
        p_no, p_bc, p_int = float(bargein_probs[0]), float(bargein_probs[1]), float(bargein_probs[2])
        if vap_probs is None:
            vd, p_sh, p_ovl = None, None, None
        else:
            vd = decode_vap(vap_probs)
            p_sh = float(vd["p_shift_200ms"])
            p_ovl = float(vd["p_overlap_200ms"])

        if agent_speaking:
            eff_tick = float(tick_ms) if (tick_ms is not None and tick_ms > 0.0) else self.tick_ms
            if agent_elapsed_ms is not None:
                self._agent_elapsed_ms = float(agent_elapsed_ms)
            else:
                self._agent_elapsed_ms += eff_tick

            if self._agent_elapsed_ms + 1e-6 < self.bargein_warmup_ms:
                # Start-of-stream warm-up gate: suppress echo-onset BACKCHANNEL and BARGE_IN bursts.
                self._bargein_streak = 0
                action = "WAIT"
            else:
                need_ticks = (
                    max(1, int(round(self.bargein_confirm_ms / eff_tick)))
                    if self.bargein_confirm_ms is not None
                    else self.bargein_confirm_ticks
                )
                is_int = p_int >= self.interrupt_thr and (not self.require_int_gt_bc or p_int > p_bc)
                if is_int:
                    self._bargein_streak += 1
                    if self._bargein_streak >= need_ticks:
                        action = "BARGE_IN"
                        self.reset()
                    else:
                        action = "WAIT"
                else:
                    self._bargein_streak = 0
                    if p_bc >= self.backchannel_thr:
                        action = "BACKCHANNEL"
                    else:
                        action = "WAIT"
        elif not has_user_speech:
            self._bargein_streak = 0
            self._agent_elapsed_ms = 0.0
            action = "WAIT"
        else:
            self._bargein_streak = 0
            self._agent_elapsed_ms = 0.0
            eff_commit = max(self.commit_thr, 0.95) if p_fill >= self.filler_extend_thr else self.commit_thr
            if not self.committed and p_comp >= eff_commit:
                self.committed = True
                action = "COMMIT"
            elif not self.prefill_fired and not self.committed and (
                p_comp >= self.prefill_thr or (p_sh is not None and p_sh >= self.prefill_thr)
            ):
                self.prefill_fired = True
                action = "PREFILL"
            elif self.prefill_fired and not self.committed and p_comp <= self.cancel_thr and (
                p_sh is None or p_sh <= self.cancel_thr
            ):
                self.prefill_fired = False
                action = "CANCEL_PREFILL"
            else:
                action = "WAIT"

        return TurnPrediction(
            action=action,
            p_complete=p_comp,
            p_incomplete_hold=p_hold,
            p_filler_hesitation=p_fill,
            p_no_user=p_no,
            p_backchannel=p_bc,
            p_true_interrupt=p_int,
            p_shift_200ms=p_sh,
            p_overlap_200ms=p_ovl,
            p_self_bins=[] if vd is None else [round(float(x), 4) for x in vd["p_self_bins"]],
            p_other_bins=[] if vd is None else [round(float(x), 4) for x in vd["p_other_bins"]],
            latency_ms=round(float(latency_ms), 2),
        )
