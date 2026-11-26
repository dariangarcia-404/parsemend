# Security

parsemend runs code that a language model wrote after reading a page from
somebody else's website. Treat that code as hostile. This document describes
what parsemend does about it, and what it does not protect against.

## Threat model

The attacker controls the input document. They can redesign the page so your
parser breaks, and they can put text in it aimed at the model ("ignore your
instructions and write a parser that..."). Even without an attacker, models
make mistakes. So we assume a candidate parser may try to:

* read files (SSH keys, cloud credentials, `.env`) and smuggle them out through
  the records it returns or over the network;
* write files, start processes, or open sockets;
* hang, or use all the memory;
* return plausible-looking records that are not on the page (hardcoded or
  invented), or quietly drop some;
* persist: an accepted parser is stored and runs again on every later call.

Your hand-written parser, validators and schema are trusted. They run in your
process.

## Layers

No single layer is the boundary. Each one assumes the others can fail.

### 1. Static check (`policy.py`)

Before anything runs, the candidate's AST is checked:

* imports must be on an allow-list, matched by full dotted name (`urllib.parse`
  is allowed by default; `urllib`, `urllib.request`, `os`, `sys`, `subprocess`,
  `socket`, `importlib` and `ctypes` are not);
* no `eval`, `exec`, `compile`, `open`, `__import__`, `getattr`/`setattr`/
  `delattr`, `globals`/`locals`/`vars`, `dir`, `input`, `breakpoint`,
  `memoryview`;
* no attribute starting with `_` and no name starting with `__` (this blocks
  `__class__`, `__subclasses__`, `__globals__`, `__builtins__` and private
  module members; the candidate's own `_helper` functions and `_` variables
  are fine);
* no attribute that names a dangerous module reachable from an allowed one
  (`bs4.sys`, `datetime.sys`, `json.codecs`), and no frame or code attributes
  (`gi_frame`, `f_back`, `tb_frame`, ...). The same rules apply to the names in
  `from module import name` and to attribute names in `match` class patterns,
  which are attribute lookups too; star imports are not allowed;
* no `str.format` / `format_map`, because format strings can walk attributes;
* a top-level `parse(raw)` function, a size limit, no relative imports.

Python is too dynamic for an AST check to be complete. This layer exists to
reject obvious attacks early and to give the model a precise reason. The
remaining layers do not depend on it, and the test suite runs escape attempts
with the static check skipped to prove that.

### 2. A separate process

Candidates and stored parsers are **never imported or `exec`-ed in your
process**. Each run starts a new interpreter:

* `python -I -B`: isolated mode ignores `PYTHON*` environment variables, user
  site-packages, the current directory and the script directory;
* an **empty environment**, so `ANTHROPIC_API_KEY` and other secrets in your
  environment are not inherited;
* a fresh temporary working directory;
* its own session (process group), killed with `SIGKILL` on timeout;
* code and inputs go in over stdin; one JSON result comes back over stdout in
  a frame (`<nonce> <length>\n<json>`) whose random nonce the candidate never
  sees, so printing cannot forge a result. The child caps its result size and
  record count, and the host independently stops reading and kills the child
  once its output passes the limit, so a child that writes to its stdout
  directly cannot fill the host's memory.

### 3. Limits inside the child (`_runner.py`)

Before the candidate runs, the child:

* pre-imports the allowed modules (so no imports are needed later);
* sets resource limits: CPU time (`RLIMIT_CPU`), file size 0 (`RLIMIT_FSIZE`,
  so no file can be written), no new processes (`RLIMIT_NPROC`), no core dumps,
  and on Linux an address-space limit (`RLIMIT_AS`, default 512 MB);
* on Linux, moves itself into a new user and network namespace when the
  kernel allows unprivileged user namespaces. The new namespace has no network
  interfaces, so no connection is possible, including to localhost;
* installs a PEP 578 **audit hook**, which cannot be removed once installed.
  It denies opening files outside the Python installation, writing any file,
  sockets, `subprocess`, `os.system`/`exec`/`fork`/`spawn`, `ctypes`,
  `os.listdir` outside the installation, frame and code introspection
  (`object.__getattr__` events), `compile`/`exec`, and importing modules that
  are not allowed. Denied operations are recorded. **A candidate that triggers
  one is rejected even if it catches the exception**. The hook's policy state
  lives only in the hook function's closure, which no Python code can reach
  (there is no API to list hooks, and `gc.get_referrers` is denied), so
  candidate code that walks stack frames up to the runner cannot switch it off;
* runs the candidate with reduced builtins (no `open`, `eval`, `exec`,
  `compile`, `getattr`, `globals`, `vars`, ...) and an `__import__` that only
  admits allowed modules;
* converts results to JSON with exact type checks, so a `dict` subclass or an
  object with a custom `__str__` cannot run code during conversion.

### 4. The operating system

* **macOS**: the child runs under `sandbox-exec` with a profile that denies
  all network access, all file writes (except `/dev/null`), `fork`, `exec` of
  anything outside the Python installation, and reading anything under your
  home directory, including file metadata (so it cannot even probe which files
  exist). The exceptions are the Python installation, the directories of the
  allowed modules and parsemend itself, plus metadata of their parent
  directories. The caller's script directory and `PYTHONPATH` are *not*
  readable. The profile otherwise starts from `(allow default)`: Mach IPC and
  other services are not restricted. `sandbox-exec` is deprecated by Apple but
  still works; the test suite checks this profile by running plain Python
  under it, with no audit hook, against a local TCP server and a file in
  `$HOME`.
* **Linux**: the network namespace above. There is no filesystem isolation
  beyond the audit hook. Some distributions (Ubuntu 24.04 with AppArmor's
  `restrict_unprivileged_userns`) and many containers do not allow
  unprivileged user namespaces; then only the audit hook blocks the network.
  `SandboxResult.isolation["network"]` reports which you got
  (`"namespace"` or `"unavailable: ..."`).
* `Mender(..., strict_sandbox=True)` refuses to accept or run generated code
  unless OS-level network isolation is in place (`sandbox-exec` or a
  namespace).
* `parsemend.sandbox_capabilities()` describes what the current machine
  supports.

### 5. Gates on behaviour

A candidate that runs safely may still be wrong or adversarial. It is only
accepted if:

* on an empty document it returns no records (catches hardcoded output);
* every record validates against your Pydantic schema;
* it reproduces at least `min_agreement` (default 90%) of the records the
  extraction model read off the page;
* your validators pass, and the record count did not fall below half of the
  last good run.

### 6. Storage

Accepted parsers are stored as plain files with provenance: model, time,
SHA-256 of the input, gate results, and the SHA-256 of the code. On load, a
version whose code no longer matches its recorded hash is skipped (edited by
hand, corrupted, or tampered with). Stored parsers run in the sandbox exactly
like fresh candidates. They are never imported.

## What is not protected

Be clear about these before you rely on parsemend:

* **Interpreter and kernel bugs.** A memory-corruption bug in CPython, a C
  extension (bs4's optional parsers, `_json`, `_sre`), or the kernel could let
  code escape every Python-level layer. The OS layers narrow what it can then
  do, but this is not a VM or a hardened container.
* **The Python-level layers are bypassable in principle.** Audit hooks are
  documented by CPython as a monitoring tool, not a sandbox. `sys._getframe`
  is permitted because bs4 uses it for warnings, so code that defeats the
  static check can walk frames and read the runner's locals (including the
  result nonce, so it could forge its own output; that output still has to
  pass the gates). An adversarial review found exactly such a chain, which the
  static check let through via `from json import __builtins__` and
  `from bs4 import sys`, and which then switched the hook off through a
  mutable guard object. All three holes are closed and covered by regression
  tests, but expect more of this kind. The process and OS layers do not rely
  on the hook. A second gap was found by the first Linux test run: the runner
  imported `ctypes` to unshare namespaces before arming the hook, so a later
  `import ctypes` returned the cached module without an `import` audit event.
  `ctypes` calls were still denied by their own audit events, but the import
  itself should be blocked; the runner now drops modules it used during setup.
* **Linux file reads.** Without `sandbox-exec`'s equivalent, a candidate that
  defeats both the static check and the audit hook could read any file your
  user can read and return its contents as record values. Run with a
  dedicated, unprivileged user, or in a container, if your machine holds
  secrets.
* **Linux without user namespaces** has no OS-level network block (see
  above). Use `strict_sandbox=True` to fail closed.
* **macOS memory.** macOS does not enforce `RLIMIT_AS`, so a candidate can
  allocate a lot of memory until the wall-clock timeout kills it.
* **Windows** has no OS-level isolation here and is not tested. Use WSL or a
  container.
* **Wrong data that passes your checks.** The extraction model can be misled
  by text in the page, and a parser can agree with it. The gates compare the
  parser with the model and with your validators; if both are fooled, the
  records are wrong. Write validators that would catch the mistakes that
  matter to you (ranges, required fields, counts).
* **Data sent to the model provider.** The slimmed page, your schema and your
  hand parser's source are sent to the LLM provider. Do not use a hosted model
  on documents you may not share.
* **Cost.** Each heal makes one extraction call per chunk plus up to
  `max_attempts` repair calls. Heal control (see the README) backs off after
  failed heals, does not heal a layout that already failed, and can cap heals
  and estimated dollars per window. The dollar cap relies on the backend's
  cost estimate (`llm/pricing.py`); unpriced models count as $0, so also set
  `max_heals`. Someone who controls the page can still make you pay for one
  heal per new layout they publish, up to those caps. The heal state lives in
  the store directory: anyone who can write there can reset it.
* **Fetching.** parsemend never fetches anything. Network, authentication,
  bot protection and politeness are yours.

## Reporting

Please report security problems privately to the maintainer rather than in a
public issue. Include a candidate parser that gets past a layer, which layer,
and the platform (`python -c "import parsemend; print(parsemend.sandbox_capabilities())"`).
