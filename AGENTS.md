# Working on sel: rules for people and agents

## Done means every backend

A change to what sel can say, or to what a program means, is done only when it
works and gives matching results on every backend:

| Backend | Where |
|---|---|
| Interpreter and compiled JAX | this repository |
| Metal, CUDA, WebGPU, and the CPU reference | [sel2metal](https://github.com/tjamescouch/sel2metal) |
| Verilog | [sel2rtl](https://github.com/tjamescouch/sel2rtl) |

- **Working in sel alone is not done.** Until the rest match, call the change
  unfinished, and name the backends that are missing.
- **Matching is tested.** Add a case to [`conformance/`](conformance/README.md)
  and run it on each backend. Results agree to the case's tolerance, or bit for
  bit where the language specifies the bits.
- **A refusal or a known-gap entry is not parity.** It records what is missing.
- **A backend you could not run is unchecked.** Say so. For example, CUDA needs
  an NVIDIA machine.

A bug fix that leaves the language and its results as specified needs only the
repository it is in.

## Changing the language

The surface is frozen in `LANGUAGE.json`. `tools/language_surface.py` says how
to change it, and that James has to agree first.

When a program needs something sel cannot say, add it to the language. Do not
work around it in one backend.
