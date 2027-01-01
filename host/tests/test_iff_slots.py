#!/usr/bin/env python3
"""IFF MACRO SLOT PLACEMENT on canary-bearing cards (2026-12-08).

The console's iff_policy hardcoded the SS0/SS1 WRITE_DW macro slots to
rows 484-487 and refused any occupied row — but both bench cards burned
0xC000001F canaries into the tail (486/487), so the compute-unlock queue
died at check/preview with "iff row 487 is occupied — macro slots must be
blank". The canaries are op-0x1F SKIP words: boundary-inert (bit5 clear)
and dispatch-inert inside an IFF window (the stream glides over them into
the factory program at 488). Contract under test:

  a. iff_macro_slots returns the canonical 484-487 on a virgin tail;
  b. it shifts DOWN past canary rows (487 -> 483-486; 486+487 -> 482-485);
  c. slot rows must be VIRGIN 0x0 — an all-ones row is inert above but
     cannot take a burn, so it is skipped as a slot and accepted above;
  d. a LIVE FF record (bit5 clear, chain != 0x1F) above every four-blank
     run leaves no legal placement -> None -> iff_policy refuses;
  e. iff_policy accepts the razk words at the shifted slots and rejects
     the stale canonical rows on a canary card;
  f. the occupied-rows ff_rows form (burn_api path) does NOT false-flag
     the inert canaries above the stream start;
  g. layouts without row_values keep the old canonical behaviour.
"""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ga100vfi.console import service as S                                  # noqa: E402
from ga100vfi.console import ga100_ff as FF                                # noqa: E402

CANARY = 0xC000001F          # bit5 clear, chain 0x1F — FF-skip + IFF-skip
SS0_HDR, SS0_VAL = 0x082381FD, 0x88888888
SS1_HDR, SS1_VAL = 0x0823823D, 0x00000008
FFREC = 0x00080000 | (7 << 6) | 1   # bit5 clear, chain 1 — a live record


def mk_rows(occupied):
    rows = {str(r): 0 for r in range(0, 488)}
    for r, v in occupied.items():
        rows[str(r)] = v
    return rows


def layout(occupied):
    return S.ff_layout_from_rows(mk_rows(occupied))


class SlotsTest(unittest.TestCase):
    def test_virgin_tail_canonical(self):
        self.assertEqual(S.iff_macro_slots(layout({250: FFREC})),
                         [484, 485, 486, 487])

    def test_canary_487_shifts_one(self):
        self.assertEqual(S.iff_macro_slots(layout({487: CANARY})),
                         [483, 484, 485, 486])

    def test_canaries_486_487_shift_two(self):
        L = layout({486: CANARY, 487: CANARY})
        self.assertEqual(S.iff_macro_slots(L), [482, 483, 484, 485])

    def test_all_ones_inert_above_not_a_slot(self):
        # 487 all-ones: blank for FF occupancy, NOT burnable -> slot run
        # shifts down; the all-ones row is an op-0x1F skip above.
        self.assertEqual(S.iff_macro_slots(layout({487: 0xFFFFFFFF})),
                         [483, 484, 485, 486])

    def test_live_ff_record_above_blocks_placement(self):
        # a real FF record at 486 would be re-dispatched as an unknown IFF
        # op (abort) under any window starting below it -> no placement
        self.assertIsNone(S.iff_macro_slots(layout({486: FFREC})))

    def test_burned_macro_blocks_second_placement(self):
        # macros already burned at 482-485: the bit5 header above every
        # remaining run is a live instruction, not a skip word -> None
        L = layout({482: SS0_HDR, 483: SS0_VAL, 484: SS1_HDR, 485: SS1_VAL,
                    486: CANARY, 487: CANARY})
        self.assertIsNone(S.iff_macro_slots(L))

    def test_no_row_values_falls_back_canonical(self):
        L = S.ff_layout_from_occupied([486, 487])   # values unknown
        self.assertEqual(S.iff_macro_slots(L), [484, 485, 486, 487])


class PolicyTest(unittest.TestCase):
    def setUp(self):
        self.L = layout({486: CANARY, 487: CANARY})

    def test_razk_words_pass_at_shifted_slots(self):
        for row, word in [(482, SS0_HDR), (483, SS0_VAL),
                          (484, SS1_HDR), (485, SS1_VAL)]:
            self.assertEqual(S.iff_policy(self.L, row, word, []), [],
                             f"row {row} word 0x{word:08X} must pass")

    def test_stale_canonical_rows_refused(self):
        issues = S.iff_policy(self.L, 487, SS1_VAL, [])
        self.assertTrue(any("outside the macro slots 482-485" in i
                            for i in issues), issues)

    def test_header_slot_requires_bit5(self):
        issues = S.iff_policy(self.L, 482, SS0_VAL, [])
        self.assertTrue(any("bit 5 clear" in i for i in issues), issues)

    def test_ff_records_at_or_above_start_refused(self):
        issues = S.iff_policy(self.L, 482, SS0_HDR, [480, 483])
        self.assertTrue(any("483" in i and "stream start" in i
                            for i in issues), issues)
        self.assertEqual(S.iff_policy(self.L, 482, SS0_HDR, [480, 481]), [])

    def test_occupied_ff_rows_do_not_false_flag_canaries(self):
        # burn_api passes ALL occupied rows as ff_rows; the canaries above
        # the start are inert skip words and must not be flagged
        ff_occ = self.L["occupied_rows"]
        self.assertEqual(S.iff_policy(self.L, 482, SS0_HDR, ff_occ), [])

    def test_no_placement_message(self):
        L = layout({486: FFREC})
        issues = S.iff_policy(L, 484, SS1_HDR, [])
        self.assertTrue(any("no legal macro slots" in i for i in issues),
                        issues)


class LayoutShapeTest(unittest.TestCase):
    def test_layout_carries_slots_and_values(self):
        L = layout({486: CANARY, 487: CANARY})
        self.assertEqual(L["iff_macro_slots"], [482, 483, 484, 485])
        self.assertEqual(L["row_values"]["486"], CANARY)
        self.assertEqual(L["row_values"]["485"], 0)
        # canaries are bit5-clear: the FF decoder boundary stays 487
        self.assertEqual(L["ff_dec_end"], 487)


def mk_full(occupied):
    """Full 512-row image with a valid factory IFF program at 488 (WRITE_DW
    op 0x1D, 2 words) and blanks elsewhere — the shape the vendored planner's
    offline reader (load_offline) needs. `occupied` overlays burned rows."""
    rows = {str(r): 0 for r in range(0, 512)}
    rows["488"] = 0x0122637D          # TRAP13-style WRITE_DW header (bit5 set)
    rows["489"] = 0x013AFFFD          # its data operand
    for r, v in occupied.items():
        rows[str(r)] = v
    return rows


class PlannerAgreementTest(unittest.TestCase):
    """The vendored planner (ga100_ff) owns master-plan row placement; the
    console guard (service.iff_policy) re-validates every burn. They MUST
    place the SS0/SS1 tuple on the SAME rows or the plan proposes rows the
    guard then refuses. Both glide down past inert op-0x1F canary words."""

    def _plan_and_slots(self, occupied):
        raw = mk_full(occupied)
        snap, err = S._ff_snapshot_from_rows(FF, raw, "0000:01:00.0")
        self.assertIsNotNone(snap, err)
        plan = FF.make_plan(snap, {"ss_override"})
        L = S.ff_layout_from_rows(raw)
        return plan, L

    def test_virgin_tail_canonical(self):
        plan, L = self._plan_and_slots({})
        self.assertEqual([r.row for r in plan.iff_records],
                         S.iff_macro_slots(L))
        self.assertEqual([r.row for r in plan.iff_records], [484, 485, 486, 487])

    def test_canary_shifts_planner_and_guard_together(self):
        plan, L = self._plan_and_slots({486: CANARY, 487: CANARY})
        slots = [r.row for r in plan.iff_records]
        self.assertEqual(slots, [482, 483, 484, 485])
        self.assertEqual(slots, S.iff_macro_slots(L))
        # every planned word passes the console guard against the same layout
        ff_occ = L.get("occupied_rows") or []
        for r in plan.iff_records:
            self.assertEqual(S.iff_policy(L, r.row, r.word, ff_occ), [],
                             f"row {r.row} word 0x{r.word:08X} refused")

    def test_planner_serves_canary_not_blocked(self):
        # the whole point: a canary card must plan, not fail-closed
        raw = mk_full({486: CANARY, 487: CANARY})
        snap, _ = S._ff_snapshot_from_rows(FF, raw, "0000:01:00.0")
        invfeat, _ = FF.inventory(snap)
        self.assertEqual(invfeat["ss_override"].blocked, "")
        self.assertTrue(invfeat["ss_override"].iff_targets)

    def test_moved_boundary_still_blocks(self):
        # a genuine bit5 row inside the FF region (the …075 brick) moves the
        # boundary itself — append_end cannot glide past it, ss_override blocks
        raw = mk_full({303: 0x00010020})
        snap, _ = S._ff_snapshot_from_rows(FF, raw, "0000:01:00.0")
        invfeat, _ = FF.inventory(snap)
        self.assertTrue(invfeat["ss_override"].blocked)


if __name__ == "__main__":
    unittest.main()
