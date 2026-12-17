# Lessons index

Written to be read AND to act as a log. Every lesson has a header (status, files it describes) and a change-log table at the
bottom. When a described file changes, update the lesson and add a row. The running project narrative is `docs/PROJECT_LOG.md`.

| File | What it teaches | Status |
|---|---|---|
| `00_map_and_workflow.md` | How all files connect, how to run each, where the output appears | current as of 2026-12-17 |
| `01_pytorch_walkthrough.md` | Every PyTorch concept used, pointed at the exact file and function, with shapes | current |
| `02_tensorflow_equivalents.md` | The same operations in TensorFlow/Keras (not installed here, snippets NOT run) | untested |
| `03_matlab_workflow.md` | How Python and MATLAB talk, what exists, what the cross-check will do | partly planned |
| `exercises/` | Fill-in exercises with self-checks for the 3-day study plan (see its README) | checks verified with reference solutions |
| `lesson_01_tensors.py` | Runnable tensor/shape lesson (Phase 0) | runs |

Convention for new lessons: `NN_topic.md` for reading, `lesson_NN_topic.py` for things you run. Mark anything not executed
as "untested". Never describe a planned file as if it exists.
