from io import BytesIO

from PIL import Image

from . import compare, picker
from .pipeline import Draft, StagePlan, Step

compare.WORTH = picker.rater

ACTIVE_PLAN = StagePlan(
    drafts=(
        Draft(start='plain', model='gpt-6.2-sol', effort='high'),
    ),
    steps=(
        Step(rewrites=(('gpt-6.2-sol', 'xhigh'),), focus=('materials', 'shape'), fallback=('gpt-6.2-sol', 'high'), info=('gate',)),
        Step(rewrites=(('gpt-6-astra', 'high'),), focus=('materials', 'shape'), fallback=('gpt-6.2-sol', 'xhigh'), info=('gate',)),
        Step(rewrites=(('gpt-6.2-sol', 'xhigh'),), fallback=('gpt-6.2-sol', 'high'), info=('gate',)),
        Step(rewrites=(('gpt-6.2-sol', 'xhigh'),), fallback=('gpt-6.2-sol', 'high'), info=('gate',)),
        Step(rewrites=(('gpt-6-astra', 'high'),), fallback=('gpt-6.2-sol', 'xhigh'), info=('gate',)),
        Step(rewrites=(('gpt-6.2-sol', 'max'),), fallback=('gpt-6.2-sol', 'xhigh'), info=('gate',), nudge=' Before anything else, compare the reference photo with the current model for small visible details that the model leaves out or simplifies, and add or sharpen the most visible of them, keeping the overall shape, proportions, pose and colours as they are.'),
        Step(rewrites=(('gpt-6-astra', 'high'),), fallback=('gpt-6.2-sol', 'xhigh'), info=('gate',), nudge=' Before anything else, compare the reference photo with the current model for small visible details that the model leaves out or simplifies, and add or sharpen the most visible of them, keeping the overall shape, proportions, pose and colours as they are.'),
        Step(rewrites=(('gpt-6.2-sol', 'xhigh'),), fallback=('gpt-6.2-sol', 'high'), info=('gate',), nudge=' Before anything else, compare the reference photo with the current model for small visible details that the model leaves out or simplifies, and add or sharpen the most visible of them, keeping the overall shape, proportions, pose and colours as they are.'),
        Step(rewrites=(('gpt-6.2-sol', 'xhigh'),), fallback=('gpt-6.2-sol', 'high'), info=('gate',), nudge=' Before anything else, compare the reference photo with the current model for small visible details that the model leaves out or simplifies, and add or sharpen the most visible of them, keeping the overall shape, proportions, pose and colours as they are.'),
        Step(rewrites=(('gpt-6.2-sol', 'xhigh'),), fallback=('gpt-6.2-sol', 'high'), info=('gate',), nudge=' Before anything else, compare the reference photo with the current model for small visible details that the model leaves out or simplifies, and add or sharpen the most visible of them, keeping the overall shape, proportions, pose and colours as they are.'),
        Step(rewrites=(('gpt-6.2-sol', 'xhigh'),), fallback=('gpt-6.2-sol', 'high'), info=('gate',), nudge=' Before anything else, compare the reference photo with the current model for small visible details that the model leaves out or simplifies, and add or sharpen the most visible of them, keeping the overall shape, proportions, pose and colours as they are.'),
        Step(rewrites=(('gpt-6.2-sol', 'xhigh'),), fallback=('gpt-6.2-sol', 'high'), patch=True, info=('gate',), nudge=' Before anything else, compare the reference photo with the current model for small visible details that the model leaves out or simplifies, and add or sharpen the most visible of them, keeping the overall shape, proportions, pose and colours as they are.'),
        Step(rewrites=(('gpt-6.2-sol', 'xhigh'),), fallback=('gpt-6.2-sol', 'high'), patch=True, info=('gate',), nudge=' Before anything else, compare the reference photo with the current model for small visible details that the model leaves out or simplifies, and add or sharpen the most visible of them, keeping the overall shape, proportions, pose and colours as they are.'),
        Step(rewrites=(('gpt-6.2-sol', 'xhigh'),), fallback=('gpt-6.2-sol', 'high'), patch=True, info=('gate',), gate_views=1, nudge=' Before anything else, compare the reference photo with the current model for small visible details that the model leaves out or simplifies, and add or sharpen the most visible of them, keeping the overall shape, proportions, pose and colours as they are.'),
        Step(rewrites=(('gpt-6.2-sol', 'xhigh'),), fallback=('gpt-6.2-sol', 'high'), patch=True, info=('gate',), gate_views=1, nudge=' Before anything else, compare the reference photo with the current model for small visible details that the model leaves out or simplifies, and add or sharpen the most visible of them, keeping the overall shape, proportions, pose and colours as they are.'),
        Step(rewrites=(('gpt-6.2-sol', 'xhigh'),), fallback=('gpt-6.2-sol', 'high'), patch=True, info=('gate',), gate_views=1, nudge=' Before anything else, compare the reference photo with the current model for small visible details that the model leaves out or simplifies, and add or sharpen the most visible of them, keeping the overall shape, proportions, pose and colours as they are.'),
        Step(rewrites=(('gpt-6.2-sol', 'xhigh'),), fallback=('gpt-6.2-sol', 'high'), patch=True, info=('gate',), gate_views=1, nudge=' Before anything else, compare the reference photo with the current model for small visible details that the model leaves out or simplifies, and add or sharpen the most visible of them, keeping the overall shape, proportions, pose and colours as they are.'),
    ),
    draft_keep=1,
    fill=0.999,
    render_cap=76,
    keep_dark=True,
)


from dataclasses import replace as _replace
from .prompts import PLAYBOOK as _PLAYBOOK
ACTIVE_PLAN = _replace(ACTIVE_PLAN, steps=tuple(_replace(step, nudge=step.nudge + _PLAYBOOK) if index in (2, 4) else step
                                               for index, step in enumerate(ACTIVE_PLAN.steps)))


ACTIVE_PLAN = _replace(ACTIVE_PLAN, tail=(ACTIVE_PLAN.steps[-1],) * 2)

_LA_NUDGE = ' This is a careful edit, not a rebuild: never remove, merge or simplify any part the module has now; every part that exists before this edit must still exist after it. Fix the details part by part where the module differs from the photo (small part shapes, edges and rims, holes, joints, trims, text and surface detail), each with a small SEARCH/REPLACE edit.'
_LA = list(ACTIVE_PLAN.steps)
for _i in (6, 8):
    assert _LA[_i].rewrites and _LA[_i].nudge, _i
    _LA[_i] = _replace(_LA[_i], rewrites=(("gpt-6.2-astra", "high"),), fallback=None, patch=True,
                       nudge=_LA_NUDGE + _LA[_i].nudge)
ACTIVE_PLAN = _replace(ACTIVE_PLAN, steps=tuple(_LA))

_P14 = 14
assert len(ACTIVE_PLAN.steps) >= _P14
ACTIVE_PLAN = _replace(ACTIVE_PLAN, steps=ACTIVE_PLAN.steps[:_P14])

_LA2_FULL = ' This is a correction of the current module, not a new design: return the complete module, built from the current code. Keep every part the module has now; never remove, merge or simplify a part to make a fix easier, and never start over. Modify the existing code part by part where it differs from the photo (part shapes, sizes and positions, edges and rims, holes, joints, trims, text and surface detail).'
_LA2 = list(ACTIVE_PLAN.steps)
for _i in (1, 4):
    assert _LA2[_i].rewrites[0][0] == 'gpt-6-astra', _i
    _LA2[_i] = _replace(_LA2[_i], rewrites=(('gpt-6.2-sol', 'xhigh'),), fallback=('gpt-6.2-sol', 'high'))
for _i in (6,):
    assert _LA2[_i].rewrites[0][0] == 'gpt-6.2-astra' and _LA2[_i].patch and _LA2[_i].nudge.startswith(_LA_NUDGE), _i
    _LA2[_i] = _replace(_LA2[_i], patch=False, nudge=_LA2_FULL + _LA2[_i].nudge[len(_LA_NUDGE):])
ACTIVE_PLAN = _replace(ACTIVE_PLAN, steps=tuple(_LA2))

_SKC = list(ACTIVE_PLAN.steps)
assert _SKC[0].focus and _SKC[0].focus[0] == 'materials', _SKC[0].focus
_SKC[0] = _replace(_SKC[0], focus=('shapekc',))
ACTIVE_PLAN = _replace(ACTIVE_PLAN, steps=tuple(_SKC))

_RL = (" Also make every raised decoration the photo shows (sculpted figures, reliefs, embossing, carved patterns, feathers"
       " and other attached pieces) as real 3D geometry, not a texture, with its size and height as in the photo.")
_FS = list(ACTIVE_PLAN.steps)
assert "small visible details" in _FS[8].nudge and "raised decoration" not in _FS[8].nudge
_FS[8] = _replace(_FS[8], nudge=_FS[8].nudge + _RL)
ACTIVE_PLAN = _replace(ACTIVE_PLAN, steps=tuple(_FS))


_S52 = list(ACTIVE_PLAN.steps)
assert _S52[0].rewrites == (('gpt-6.2-sol', 'xhigh'),) and _S52[0].focus == ('shapekc',), _S52[0]
_S52[0] = _replace(_S52[0], rewrites=(('gpt-6.2-astra', 'xhigh'),), fallback=('gpt-6.2-sol', 'xhigh'))
ACTIVE_PLAN = _replace(ACTIVE_PLAN, steps=tuple(_S52))


_H026 = (" Give every material that shows a surface pattern, print, grain, weave or label in the photo a colour map that"
         " reproduces it: a small DataTexture drawn in code on the right face, with UVs on that geometry. Keep a flat color"
         " only where the photo shows a plain surface.")
_H027 = (" Set each material's metalness and roughness from the photo: keep metal where a part looks metallic and gloss where"
         " it shines, and make a part matte only where the photo shows a matte surface.")
_H036 = (" The judge also looks at the object straight on from slightly below, so build the underside as the photo implies:"
         " feet, rims, bases and closed bottoms with real thickness, never left open or missing.")
_ST = list(ACTIVE_PLAN.steps)
assert _ST[1].focus and _ST[1].focus[0] == 'materials' and _ST[1].nudge == '', _ST[1]
_ST[1] = _replace(_ST[1], nudge=_H026 + _H027)
assert _ST[0].focus == ('shapekc',) and _ST[0].rewrites == (('gpt-6.2-astra', 'xhigh'),) and _ST[0].nudge == '', _ST[0]
_ST[0] = _replace(_ST[0], nudge=_H036)
ACTIVE_PLAN = _replace(ACTIVE_PLAN, steps=tuple(_ST))


ACTIVE_PLAN = _replace(ACTIVE_PLAN, draft_review=True)
_PLAN_62 = _replace(ACTIVE_PLAN, astra63=False, strict_gate_from=4)
_PLAN_63 = ACTIVE_PLAN


_R1H = list(ACTIVE_PLAN.steps)
assert _R1H[0].rewrites == (('gpt-6.2-astra', 'xhigh'),) and _R1H[0].focus == ('shapekc',), _R1H[0]
_R1H[0] = _replace(_R1H[0], rewrites=(('gpt-6.2-astra', 'high'),))
ACTIVE_PLAN = _replace(ACTIVE_PLAN, steps=tuple(_R1H))


_E63 = list(ACTIVE_PLAN.steps)
assert _E63[1].rewrites == (('gpt-6.2-sol', 'xhigh'),) and _E63[1].focus[0] == 'materials' and _E63[1].nudge == _H026 + _H027, _E63[1]
_E63[1] = _replace(_E63[1], rewrites=(('gpt-6.2-astra', 'high'),), fallback=('gpt-6.2-sol', 'xhigh'))
ACTIVE_PLAN = _replace(ACTIVE_PLAN, steps=tuple(_E63))

_STK = list(_PLAN_62.steps)
assert _STK[6].nudge.startswith(_LA2_FULL) and _STK[8].nudge.startswith(_LA_NUDGE) and _STK[8].patch, (_STK[6], _STK[8])
for _i in range(3, len(_STK)):
    _nudge = _LA_NUDGE + _STK[_i].nudge[len(_LA2_FULL):] if _STK[_i].nudge.startswith(_LA2_FULL) else _STK[_i].nudge
    _STK[_i] = _replace(_STK[_i], rewrites=(('gpt-6.2-sol', 'high'),), fallback=None, patch=True, nudge=_nudge)
_PLAN_STK = _replace(_PLAN_62, steps=tuple(_STK), tail=(_STK[-1],) * 2, clay_review=True, late_drops=True,
                     draft_review_call=('gpt-6.2-sol', 'xhigh', 32768), review_steps=(4, 5, 6, 7, 8, 9))


def _from_scratch(plan: StagePlan, model: str, effort: str = 'xhigh') -> StagePlan:
    first = plan.steps[0]
    assert first.rewrites == (('gpt-6.2-astra', 'xhigh'),) and first.focus == ('shapekc',), first
    return _replace(plan, drafts=(Draft(start='plain', model=model, effort=effort),), draft_keep=1,
                    draft_nudge=first.nudge.strip(), standby=plan,
                    steps=(_replace(first, rewrites=(), fallback=None), *plan.steps[1:]))


def _in_lines(plan: StagePlan, lines: int, apart: int, after: int) -> StagePlan:
    return _replace(plan, lines=lines, line_steps=apart, steps=plan.steps[:apart + after], tail=(), strict_gate_from=apart)


def _paired(plan: StagePlan, apart: int, after: int) -> StagePlan:
    return _in_lines(_replace(plan, drafts=plan.drafts * 2), 2, apart, after)


_PARTSTEP = (" This is the parts step. Go over the photo from top to bottom and list every part it shows, the small ones too: knobs,"
             " buttons, screws, straps, handles, feet, trims, seams, leaves, stones and the like. Compare that list with the current"
             " model and put all of these right in this one reply: every small part that is missing, built as real geometry at its"
             " place, size and colour; every middle-sized part that is missing or only hinted at; every part that is plainly too"
             " large or too small, brought to its size in the photo; every part whose colour or material differs from the photo;"
             " every plain surface where the photo shows a pattern, a print or a texture. Many small missing parts together are as"
             " visible as one large one, so do not stop after the first few: write repeated ones with short loops and shared"
             " helpers to keep the code compact. Do not add a part the photo does not show. Keep the pose, the overall proportions"
             " and every part that already matches as they are.")


def _by_parts(plan: StagePlan, *steps: int) -> StagePlan:
    return _replace(plan, steps=tuple(_replace(step, nudge=_PARTSTEP) if index in steps else step for index, step in enumerate(plan.steps)))


_PARTS = (" Before anything else, compare the reference photo with the current model part by part and find what a viewer would see"
          " as wrong at first glance. Fix these, the ones that cover the most of the picture first: a part the photo shows that the"
          " model lacks or only hints at with a stub or a plain block; a part whose colour or material plainly differs from the"
          " photo; a part with the wrong shape or size, or in the wrong place; a plain surface where the photo shows a pattern, a"
          " print or relief. Finish the two or three biggest of them completely, with real geometry where the photo shows depth,"
          " instead of many tiny touches. Do not add a part the photo does not show. Keep the pose, the overall proportions and"
          " every part that already matches as they are.")
_PARTSTEP_EDIT = _PARTSTEP.replace("keep the code compact", "keep the edit compact")
assert _PARTSTEP_EDIT != _PARTSTEP


def _first_on_sol(plan: StagePlan) -> StagePlan:
    first = plan.steps[0]
    assert first.rewrites == (('gpt-6.2-astra', 'xhigh'),) and first.focus == ('shapekc',), first
    return _replace(plan, steps=(_replace(first, rewrites=(('gpt-6.2-sol', 'xhigh'),), fallback=('gpt-6.2-sol', 'high')), *plan.steps[1:]))


_PARTS_EDIT = Step(rewrites=(('gpt-6.3-astra', 'high'),), fallback=('gpt-6.3-astra', 'medium'), patch=True, numbered=True,
                   info=('gate',), nudge=_PARTSTEP_EDIT)
_PARTS_EDITS = (_replace(_PARTS_EDIT, nudge=_PARTS), *(_PARTS_EDIT,) * 5,
                _replace(_PARTS_EDIT, rewrites=(('gpt-6.2-sol', 'high'),), fallback=None))


def _late_parts(plan: StagePlan, rounds: int) -> StagePlan:
    return _replace(plan, steps=plan.steps[:rounds], tail=(), strict_gate_from=0, finals=_PARTS_EDITS, whole=plan)


_DETAILS = _PLAN_62.steps[9].nudge
assert _DETAILS.startswith(' Before anything else, compare the reference photo with the current model for small visible details') and _DETAILS.endswith('as they are.')
_DETAIL_EDITS = tuple(_replace(step, nudge=_DETAILS) for step in _PARTS_EDITS)
_CHECKED = ("\n\nThe current module is checked work, not a draft. Change a part only when you can name what is wrong with it against"
            " the photo. Copy every other part as it is, with its code, numbers, colours and textures unchanged: do not"
            " re-estimate, re-tune or re-write it on the way. A part the judge's notes say both versions capture, or name as"
            " better in the current module, counts as right unless the same notes or the photo show a fault in it. This limits"
            " nothing you fix: any part the photo or the notes show wrong, simplified or missing you may change, rebuild or add"
            " as boldly as the fix needs.")


def _by_details(plan: StagePlan) -> StagePlan:
    assert plan.finals == _PARTS_EDITS
    return _replace(plan, finals=_DETAIL_EDITS)


_FIRST = (" Write the edit blocks in the order of how much they change the picture, the most visible one first, wherever they are in"
          " the code, and keep the whole reply under 12,000 tokens: when that is too little for everything, leave the smallest"
          " changes out.")


def _most_visible_first(plan: StagePlan) -> StagePlan:
    return _replace(plan, finals=tuple(_replace(step, nudge=step.nudge + _FIRST) for step in plan.finals))


def _one_strong_edit(plan: StagePlan) -> StagePlan:
    first, *others = plan.finals
    return _replace(plan, finals=(first, *(_replace(step, only_first=True) for step in others)))


_SHORT = _FIRST.replace("12,000", "5,000")
assert _SHORT != _FIRST
_LAST_EDIT = Step(rewrites=(('gpt-6.2-sol', 'high'),), patch=True, numbered=True, info=('gate',), gate_views=0)
_LAST_REWRITE = _replace(_LAST_EDIT, patch=False, numbered=False)
_LAST_EDITS = (
    _replace(_LAST_REWRITE, nudge=_PARTS),
    _replace(_LAST_EDIT, focus=('materials',), nudge=_H026 + _H027),
    _replace(_LAST_EDIT, focus=('shape',), nudge=_H036),
    _replace(_LAST_EDIT, nudge=_PARTSTEP_EDIT),
    _replace(_LAST_REWRITE, focus=('materials',), nudge=_H026 + _H027),
    _replace(_LAST_EDIT, nudge=_DETAILS),
)
_SHORT_EDIT = _replace(_DETAIL_EDITS[0], rewrites=(('gpt-6.3-astra', 'medium'),), fallback=None, nudge=_DETAILS + _SHORT)


def _many_cheap_edits(plan: StagePlan, number: int) -> StagePlan:
    return _replace(plan, finals=(_replace(plan.finals[-1], rewrites=(('gpt-6.2-sol', 'high'),), fallback=None),) * number)


_DEPTH = (" Before anything else, compare the reference photo with the current model for the depth of its small details, and"
          " bring out the most visible of them where the photo has them: the thin dark line of shadow where one part meets"
          " another, under rims, bands and overlaps, and in gaps; deep dark grooves in carving, folds, stitching and engraving"
          " instead of one even tone; crisp small relief such as pits, dents, scratches and grain instead of soft bumps; edges"
          " and rims that catch the light where they do in the photo. Make them with geometry or with a color map drawn in code"
          " on that part, and add none that the photo does not show. Keep the overall shape, proportions, pose and colours as"
          " they are.")
_SOL_EDITS = (
    _replace(_LAST_EDIT, nudge=_DETAILS),
    _replace(_LAST_EDIT, nudge=_DEPTH),
    _replace(_LAST_EDIT, focus=('materials',), nudge=_H026 + _H027),
    _replace(_LAST_EDIT, nudge=_PARTS),
    _replace(_LAST_EDIT, focus=('shape',), nudge=_H036),
    _replace(_LAST_EDIT, nudge=_PARTSTEP_EDIT),
)


def _with_checked_max(plan: StagePlan) -> StagePlan:
    last = plan.steps[5]
    assert last.rewrites == (('gpt-6.2-sol', 'max'),) and not last.patch and last.nudge == _DETAILS, last
    return _replace(plan, steps=(*plan.steps[:5], _replace(last, nudge=last.nudge + _CHECKED), *plan.steps[6:]))


def _by_lines(plan: StagePlan, *steps: int) -> StagePlan:
    assert all(plan.steps[index].rewrites == (('gpt-6.2-sol', 'xhigh'),) and not plan.steps[index].patch for index in steps), plan.steps
    return _replace(plan, steps=tuple(_replace(step, rewrites=(('gpt-6.2-sol', 'high'),), fallback=None, patch=True, numbered=True)
                                      if index in steps else step for index, step in enumerate(plan.steps)))


def _bare_lines(plan: StagePlan, *bare: int) -> StagePlan:
    path = plan.steps[:plan.line_steps]
    plain = tuple(_replace(step, focus=(), nudge='') for step in path)
    return _replace(plan, line_paths=tuple(plain if line in bare else path for line in range(plan.lines)))


OTHER_PLANS = {
    'r13j': _PLAN_62,
    'so': _from_scratch(_PLAN_62, 'gpt-6.3-astra'),
    'sok': _from_scratch(_PLAN_STK, 'gpt-6.3-astra'),
    'sk63': _replace(_PLAN_STK, astra63=True),
    'stk': _PLAN_STK,
    'sh2': _paired(_from_scratch(_PLAN_62, 'gpt-6.3-astra', 'high'), 4, 1),
    'ltk': _replace(_in_lines(_from_scratch(_PLAN_62, 'gpt-6.3-astra', 'high'), 2, 3, 0), strict_gate_from=0, finals=_PARTS_EDITS),
    'lk': _late_parts(_first_on_sol(_PLAN_62), 5),
    'hk': _late_parts(_from_scratch(_PLAN_62, 'gpt-6.3-astra', 'high'), 4),
    'ltkd': _by_details(_replace(_in_lines(_from_scratch(_PLAN_62, 'gpt-6.3-astra', 'high'), 2, 3, 0), strict_gate_from=0, finals=_PARTS_EDITS)),
    'lkd': _by_details(_late_parts(_with_checked_max(_first_on_sol(_PLAN_62)), 6)),
    'hkd': _by_details(_late_parts(_from_scratch(_PLAN_62, 'gpt-6.3-astra', 'high'), 4)),
    'hkl': _by_details(_late_parts(_by_lines(_from_scratch(_PLAN_62, 'gpt-6.3-astra', 'high'), 1, 2, 3), 4)),
}
OTHER_PLANS['hks'] = _replace(OTHER_PLANS['hkl'], last_pick=True)
OTHER_PLANS['kul'] = _replace(OTHER_PLANS['hkl'], finals=OTHER_PLANS['hkl'].finals[:1], last_edits=_SOL_EDITS, whole=None)


def _without_our_hints(plan: StagePlan) -> StagePlan:
    first, second = plan.steps[:2]
    assert (first.nudge, second.nudge) == (_H036, _H026 + _H027), plan.steps[:2]
    return _replace(plan, draft_review=False, steps=(_replace(first, nudge=''), _replace(second, nudge=''), *plan.steps[2:]))


OTHER_PLANS['kuw'] = _replace(_without_our_hints(OTHER_PLANS['lk']), finals=(_replace(OTHER_PLANS['lk'].finals[0], rescue=False),),
                              last_edits=_SOL_EDITS, whole=None)
OTHER = 'kuw'
ABOVE_SIDE = 1328
ABOVE_PLANS = {
    's': _from_scratch(_PLAN_63, 'gpt-6.2-astra'),
    'lt': _in_lines(_from_scratch(_PLAN_63, 'gpt-6.2-astra', 'high'), 2, 4, 1),
    'ltp': _by_parts(_in_lines(_from_scratch(_PLAN_63, 'gpt-6.2-astra', 'high'), 2, 4, 1), 3, 4),
    'lt3': _in_lines(_from_scratch(_PLAN_63, 'gpt-6.2-astra', 'high'), 3, 3, 1),
    'sh2': _paired(_from_scratch(_PLAN_63, 'gpt-6.2-astra', 'high'), 3, 1),
    'ltk': _replace(_in_lines(_from_scratch(_PLAN_63, 'gpt-6.2-astra', 'high'), 2, 3, 0), strict_gate_from=0, finals=_PARTS_EDITS),
    'lk': _late_parts(_first_on_sol(_PLAN_63), 5),
    'hk': _late_parts(_from_scratch(_PLAN_63, 'gpt-6.2-astra', 'high'), 4),
    'ltkd': _by_details(_replace(_in_lines(_from_scratch(_PLAN_63, 'gpt-6.2-astra', 'high'), 2, 3, 0), strict_gate_from=0, finals=_PARTS_EDITS)),
    'lkd': _by_details(_late_parts(_with_checked_max(_first_on_sol(_PLAN_63)), 6)),
    'hkd': _by_details(_late_parts(_from_scratch(_PLAN_63, 'gpt-6.2-astra', 'high'), 4)),
    'hkx': _by_details(_late_parts(_from_scratch(_PLAN_63, 'gpt-6.2-astra'), 4)),
    'ltx': _bare_lines(_in_lines(_from_scratch(_PLAN_63, 'gpt-6.2-astra'), 2, 4, 0), 1),
    'lp3': _replace(_bare_lines(_in_lines(_by_lines(_from_scratch(_PLAN_63, 'gpt-6.2-astra'), 1, 2, 3), 3, 4, 0), 1, 2),
                    gate_by=('gpt-6.1-terra', 'medium')),
    'hky': _most_visible_first(_by_details(_late_parts(_from_scratch(_PLAN_63, 'gpt-6.2-astra'), 4))),
    'lpe': _replace(_most_visible_first(_by_details(_replace(
        _bare_lines(_in_lines(_by_lines(_from_scratch(_PLAN_63, 'gpt-6.2-astra'), 1, 2, 3), 2, 4, 0), 1),
        strict_gate_from=0, finals=_PARTS_EDITS))), gate_by=('gpt-6.1-terra', 'medium')),
    'hkq': _replace(_most_visible_first(_by_details(_late_parts(_by_lines(_from_scratch(_PLAN_63, 'gpt-6.2-astra', 'high'), 1, 2, 3), 4))),
                    gate_by=('gpt-6.1-terra', 'medium')),
    'hkp': _replace(_most_visible_first(_by_details(_late_parts(_by_lines(_from_scratch(_PLAN_63, 'gpt-6.2-astra'), 1, 2, 3), 4))),
                    gate_by=('gpt-6.1-terra', 'medium')),
}
ABOVE_PLANS['hkr'] = _many_cheap_edits(ABOVE_PLANS['hkp'], 8)
ABOVE_PLANS['t3'] = _replace(ABOVE_PLANS['lp3'], last_pick=True)
ABOVE_PLANS['kust'] = _replace(ABOVE_PLANS['hkp'], finals=(_SHORT_EDIT,), last_edits=_LAST_EDITS, whole=None)
ABOVE_PLANS['lpx'] = _replace(ABOVE_PLANS['lpe'], terra_picks=True)
ABOVE_PLANS['lpl'] = _replace(ABOVE_PLANS['lpx'], drafts=ABOVE_PLANS['hkq'].drafts,
                              finals=(*ABOVE_PLANS['lpx'].finals[:-1], _replace(ABOVE_PLANS['lpx'].finals[-1], only_first=True)))
ABOVE_PLANS['kuh'] = _replace(ABOVE_PLANS['kust'], drafts=ABOVE_PLANS['hkq'].drafts)
ABOVE_PLANS['lpk'] = _one_strong_edit(ABOVE_PLANS['lpl'])
_SHORT_PASSES = (
    "",
    ("\n\nA strict evaluator will see the photo and the module from each of these four cameras and answer one question: which model is"
     " the more faithful 3D reproduction of the reference? 0 is a perfect match, 3 is slight shape differences or missing small"
     " details, 5 is wrong style or significant details missing. For each of the four close-ups name the one thing that would make"
     " this evaluator prefer another model, and correct those four things in this reply."),
    _H026 + _H027,
    (" In this pass be a strict judge first. Name to yourself the ten largest visible differences between the photo and the module,"
     " of any kind, and correct all ten in this reply, largest first. A correction has to be visible at a glance."),
)
ABOVE_PLANS['lpk'] = _replace(ABOVE_PLANS['lpk'], fan=tuple(
    Step(rewrites=(('gpt-6-luna', 'xhigh'),), patch=True, numbered=True, nudge=nudge) for nudge in _SHORT_PASSES * 2))


def _second_edit(plan: StagePlan) -> StagePlan:
    first, second, *others = plan.finals
    assert first.rewrites == second.rewrites == (('gpt-6.3-astra', 'high'),) and second.only_first and len(plan.line_paths) == 2, plan.finals
    return _replace(plan, lines=1, line_paths=plan.line_paths[1:], line_numbers=(1,), fan_held=6,
                    finals=(_replace(first, least=-0.25), _replace(second, nudge=_PARTS + _FIRST, only_first=False, gate_views=0, least=0.0), *others))


def _own_edits(plan: StagePlan) -> StagePlan:
    hinted, bare = plan.line_paths
    first, second, *others = _second_edit(plan).finals
    return _replace(plan, line_paths=(bare[:3], hinted[:3]), line_numbers=(1, 0), own_edits=True, fan_held=6, finals=(_replace(first, gate_views=0), second, *others))


ABOVE_PLANS['one'] = _second_edit(ABOVE_PLANS['lpk'])
ABOVE_PLANS['twin'] = _own_edits(ABOVE_PLANS['lpk'])


def _seen_close(plan: StagePlan) -> StagePlan:
    return _replace(plan, finals=tuple(_replace(step, close=step.nudge.startswith(_DETAILS)) for step in plan.finals))


ABOVE_PLANS['lpkc'] = _seen_close(ABOVE_PLANS['lpk'])
ABOVE_PLANS['twinc'] = _seen_close(_own_edits(_bare_lines(ABOVE_PLANS['lpk'], 0, 1)))


def _always_strong(plan: StagePlan) -> StagePlan:
    return _replace(plan, strong_edits=True, finals=tuple(step if step.only_first else _replace(step, fallback=None) for step in plan.finals))


def _two_rounds(plan: StagePlan) -> StagePlan:
    return _replace(plan, line_paths=tuple(path[:3] for path in plan.line_paths))


_ASKS = {'details': _DETAILS + _FIRST, 'strict': _SHORT_PASSES[1] + _FIRST, 'materials': _H026 + _H027 + _FIRST}


def _with_close_passes(plan: StagePlan, *asks: tuple[str, str]) -> StagePlan:
    return _replace(plan, fan=(*plan.fan, *(
        Step(rewrites=(('gpt-6.1-terra', effort),), patch=True, numbered=True, nudge=_ASKS[name], close=True) for name, effort in asks)))


_CLOSE_SMALL = (*(('details', 'xhigh'),) * 4, *(('details', 'high'),) * 2, ('strict', 'xhigh'), ('materials', 'xhigh'))
_CLOSE_LARGE = (*(('details', 'high'),) * 3, *(('details', 'xhigh'),) * 3)
ABOVE_PLANS['ones'] = _always_strong(ABOVE_PLANS['one'])
ABOVE_PLANS['onesf'] = _with_close_passes(ABOVE_PLANS['ones'], *_CLOSE_LARGE)
ABOVE_PLANS['one2f'] = _with_close_passes(_two_rounds(ABOVE_PLANS['ones']), *_CLOSE_LARGE)
ABOVE_PLANS['lpkcf'] = _with_close_passes(_two_rounds(ABOVE_PLANS['lpkc']), *_CLOSE_SMALL)
ABOVE_PLANS['one2c'] = _with_close_passes(_two_rounds(_always_strong(_seen_close(ABOVE_PLANS['one']))), *_CLOSE_SMALL)
_LARGE_PARTS = (
    ' Before writing code, name the three to five largest visible parts in the photo and in the current front views. For '
    'each, compare its width and height relative to the whole object, its center relative to adjacent parts, its tilt, and '
    "which part overlaps which. Identify the single largest mismatch in those relationships and fix that part's geometry or "
    'position in this rewrite. Make the corrected relationship visible in the renders. Do not substitute tiny surface '
    'details for this correction; do not move or rebuild parts whose layout already matches. Keep the existing colors, '
    'materials, text, openings and pose unless the photo clearly requires a change.'
)


def _large_parts_first(plan: StagePlan) -> StagePlan:
    draft, edit, *rest = plan.line_paths[0]
    return _replace(plan, line_paths=((draft, _replace(edit, nudge=edit.nudge + _LARGE_PARTS), *rest), *plan.line_paths[1:]))


ABOVE_PLANS['one2f'] = _large_parts_first(ABOVE_PLANS['one2f'])
ABOVE, BELOW = 'one2f', 'one2c'
_PLAN_ABOVE = ABOVE_PLANS[ABOVE]
ACTIVE_PLAN = OTHER_PLANS[OTHER]


def plan_for(image: bytes) -> StagePlan:
    return _PLAN_ABOVE if Image.open(BytesIO(image)).size == (ABOVE_SIDE, ABOVE_SIDE) else ACTIVE_PLAN
