# Known issues and potential fixes

Issues found while developing TunaEvolve that are not fixed yet, with the
evidence and a proposed fix.

## Prompts repeat the immutable code of every program

**Where:** `construct_eval_history_msg` in `shinka/prompts/prompts_base.py`,
called by `PromptSampler.sample` (`shinka/core/sampler.py`).

**Issue:** the prompt of a generation shows every inspiration program (archive
and top-k) in full, as well as the current program. The code outside the
EVOLVE-BLOCK (module docstring, imports, constants, entry point) is the same in
every program and can't be changed, yet it is repeated once per program.

**Evidence:** in a component test run (`tests/component/tuna_evolve.py`,
`spread_points` task, 4 archive and 2 top-k inspirations), the prompts grew
from 3.2k characters (generations 1-2, one program) to about 12k (generation 6
on, seven programs). Each program carried 670 characters of code outside the
EVOLVE-BLOCK, more than its evolved code (346 characters at generation 0,
about 880 at generation 14). At generation 9, the repeated outside code took
4.7k of the 12k characters, more than the evolved code of the seven programs
together (4.1k).

This matters for training: DPO drops the preference pairs whose prompt alone
has `max_length` tokens or more, and the length of the prompts grows with the
number of inspiration programs rather than with the evolved code.

**Proposed fix:** show the inspiration programs as the code of their
EVOLVE-BLOCK only, under a short note that the rest of the program is the same
as in the current program, which is still shown in full. That would save about
35% of the prompt with seven programs. It may also help diff patches: in the
same run, 10 of the 22 SEARCH blocks that didn't match copied the code after
the EVOLVE-BLOCK (`# EVOLVE-BLOCK-END` and the entry point), which the
programs of the prompt show every time.

**Related, in the same function:** the heading is repeated, without
distinction, when both archive and top-k inspirations are shown
(`construct_eval_history_msg` is called once for each): give each group its
own heading, e.g. "Diverse prior programs" and "Best prior programs".
