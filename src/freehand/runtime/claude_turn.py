"""Claude through the official Claude Code runtime, one reply at a time (the `claude-agent` provider).

Standard library only. `ClaudeTurn` builds the request the Anthropic provider would send and gives it to
`python -m freehand.claude_turn`, which has Claude Code send it to the model once and returns the reply. The loop, the
transcript, the tools and their execution stay Freehand's. docs/claude-agent.md says what Claude Code adds to the
request on the way.
"""
from __future__ import annotations

import atexit
import json
import os
import pathlib
import queue
import re
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable

try:
    from . import auth, providers, pylaunch
except ImportError:
    import auth
    import providers
    import pylaunch

INSTALL = ("The claude-agent provider needs the Claude Agent SDK that has single_inference() in Freehand's own "
           "environment, and the claude executable: see docs/claude-agent.md.")
RESULTS_LAST = ("Claude Code adds a line of its own after tool results that no text follows, and the transcript "
                "would not hold it. Keep status_line on with the claude-agent provider.")
NO_SIGN_IN = "Claude Code is given an Anthropic API key and nothing else: no Claude sign-in is read or offered."
# Who signs the requests is the provider's `auth` setting: an Anthropic API key that Freehand gives Claude Code
# ("api_key", the default), or the sign-in Claude Code holds itself ("claude_code"), for which Freehand gives it no
# key. Anthropic lets an application route requests through a Claude subscription only with its approval, so the
# second stays off unless the person turns it on for themselves on their own machine. docs/claude-agent.md has the
# terms it rests on. The anthropic provider's older `claude_agent` setting (true, "sign_in") still names the same two.
KEY, SIGN_IN = "api_key", "sign_in"
SIGN_IN_AUTH = "claude_code"
SIGN_IN_SWITCH = "FREEHAND_CLAUDE_SIGN_IN"
EXTRA_USAGE_SWITCH = "FREEHAND_CLAUDE_EXTRA_USAGE"
SIGN_IN_OFF = ("Claude Code's own sign-in is not a route Freehand offers: Anthropic's terms let an application send "
               "requests under a Claude subscription only with Anthropic's approval. Nothing was sent, and no API key "
               "is used in its place. docs/claude-agent.md says what this is and when it may be used.")
SIGN_IN_ADDRESS = ("With Claude Code's own sign-in, requests go to Anthropic's own address and nowhere else: a sign-in "
                   "is never sent to another address. Unset api_base, or use an API key.")
SIGN_IN_REFUSED = ("Anthropic did not accept Claude Code's sign-in (HTTP 401): {detail} Sign in again with "
                   "`claude auth login`. No API key is used in its place.")
EXTRA_USAGE = ("Claude Code reports that this reply was billed as extra usage on the Claude account, beyond the "
               "plan's limit.")
EXTRA_USAGE_STOP = ("A reply was billed as extra usage on the Claude account, beyond the plan's limit{kind}, so "
                    "Freehand sends nothing more that this limit counts until it resets. Extra usage is the "
                    "account's own setting (`/usage-credits` in Claude Code); no setting of a single run turns it "
                    "off. To go on at that price, set " + EXTRA_USAGE_SWITCH + "=1.")
EXTRA_USAGE_NEXT = ("Claude Code reports that the Claude plan's limit is reached{kind} and that extra usage is turned "
                    "on for the account, so the next request would be billed as extra usage. Freehand sends nothing "
                    "more that this limit counts until it resets{when}. Extra usage is the account's own setting "
                    "(`/usage-credits` in Claude Code); no setting of a single run turns it off. To go on at that "
                    "price, set " + EXTRA_USAGE_SWITCH + "=1.")
PLAN_LIMIT = ("The Claude plan's limit is reached{kind}{when}. Claude Code sent nothing more, and Freehand does not "
              "try again or use an API key in its place.")
UNTESTED_SWITCH = "FREEHAND_CLAUDE_UNTESTED_VERSION"
UNTESTED = ("Claude Code {version} is used on your approval (" + UNTESTED_SWITCH + "): Freehand's one-request checks "
            "have not been run against that version (see docs/claude-agent.md). Each reply is still checked.")
BAD_APPROVAL = (UNTESTED_SWITCH + " names the one Claude Code version it approves, exactly, such as 2.1.360; "
                "{value!r} is not a version, so nothing was sent.")
SWEPT = ("Removed {count} Claude Code session file(s) that a Freehand which was stopped without warning had left in "
         "Claude Code's directory.")
KEPT = ("Left {count} Claude Code session file(s) of an earlier Freehand where they are: they were changed or "
        "continued after Freehand wrote them, so they are no longer Freehand's to remove.")
STOPPED = ("Stopped {count} Claude Code process(es) that a Freehand which was stopped without warning had left "
           "running.")
STILL_RUNNING = ("{count} Claude Code process(es) of an earlier Freehand could not be stopped; the session file of "
                 "each stays where it is until one can.")
UNKNOWN_ROUTE = 'claude_agent is true (an Anthropic API key) or "sign_in"; {value!r} is neither, so nothing was sent.'
UNKNOWN_AUTH = ('With the claude-agent provider, auth is "api_key" (an Anthropic API key, the default) or '
                '"claude_code"; {value!r} is neither, so nothing was sent.')
TWO_ROUTES = ("The settings name two different credentials for Claude Code (auth {auth!r} and claude_agent "
              "{legacy!r}), so nothing was sent. Remove claude_agent.")
ALREADY_GONE = "it was already gone"         # the SDK's word for a record whose file is not there any more
RUNNING = "its Claude Code is still running" # and for one whose Claude Code it could not stop
STOP_WAIT = 10.0     # seconds an adapter gets to stop Claude Code and tidy up when asked, before both are killed
LEAVE_WAIT = 3.0     # seconds it gets to leave by itself once its input ends or it is told to terminate
# What would choose Claude Code's sign-in, endpoint or settings for it. Freehand names those itself, for each request.
THEIRS = ("ANTHROPIC_", "CLAUDE_", "AWS_BEARER_TOKEN_BEDROCK")


class ClaudeTurnError(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status
        self.answered = False
        self.plan: dict[str, Any] = {}           # the plan's state as Claude Code last reported it, if it did


def adapter_env(env: Any = None) -> dict[str, str]:
    """The adapter's environment: this process's, without the variables that configure Claude Code."""
    out = {k: v for k, v in pylaunch.child_env(env).items() if not k.startswith(THEIRS)}
    out["PYTHONUNBUFFERED"] = "1"
    return out


def config_dir() -> str:
    """Claude Code's configuration directory for these calls: Freehand's own, so the person's Claude Code settings,
    sessions and sign-in are neither read nor written."""
    path = auth.home() / "claude-agent"
    path.mkdir(mode=0o700, exist_ok=True)
    return str(path)


def records_dir() -> str:
    """Freehand's own folder for the records of the session files it has Claude Code read. A call removes its file
    when it ends; one whose process was killed is found again by its record and removed then."""
    return str(auth.home() / "claude-agent-records")


def approved_version() -> str | None:
    """The one Claude Code version the person approved although Freehand's one-request checks were not run against
    it. An exact version and nothing wider: an approval of "any" would not be an approval of what is installed when
    Claude Code next updates itself. A value that is not a version is refused, not read as yes or no."""
    value = os.environ.get(UNTESTED_SWITCH)
    if not value:
        return None
    if not re.fullmatch(r"\d+(\.\d+)+[\w.+-]*", value):
        raise ClaudeTurnError(BAD_APPROVAL.format(value=value))
    return value


def route(cfg: Any) -> str:
    """Which credential Claude Code is to use, from the settings alone: KEY or SIGN_IN. Settings that name neither,
    or both, are an error; nothing is guessed."""
    legacy, mode = cfg.get("claude_agent"), cfg.get("auth")
    if cfg.get("provider") != providers.CLAUDE_AGENT:
        # The older spelling, on the anthropic provider, where auth never chose between the two.
        if mode not in (None, "auto", "api_key"):
            raise providers.HTTPStatusError(400, UNKNOWN_AUTH.format(value=mode))
        if legacy is True:
            return KEY
        if legacy == SIGN_IN:
            return SIGN_IN
        raise providers.HTTPStatusError(400, UNKNOWN_ROUTE.format(value=legacy))
    chosen = (KEY if mode in (None, "auto", "api_key") else SIGN_IN if mode == SIGN_IN_AUTH else None)
    if chosen is None:
        raise providers.HTTPStatusError(400, UNKNOWN_AUTH.format(value=mode))
    if legacy not in (None, False) and legacy != (True if chosen == KEY else SIGN_IN):
        raise providers.HTTPStatusError(400, TWO_ROUTES.format(auth=mode, legacy=legacy))
    return chosen


def alive(pid: Any) -> bool:
    """Whether a process with this id still exists. Unknown counts as gone where it cannot be asked."""
    if os.name == "nt" or not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return True


class Bridge:
    """JSON lines to and from the adapter process, which holds the Python 3.10+ SDK."""

    def __init__(self) -> None:
        self.process: Any = None
        self.events: Any = queue.Queue()
        self.lock = threading.Lock()                 # one call at a time
        self.writing = threading.Lock()              # one writer on the adapter's input at a time
        self.interrupted = threading.Event()         # close() during a call: the call stops itself
        self.sequence = 0
        self.runtime: Any = None                     # Claude Code's process id while a call runs
        self.last_stop = ""                          # how the last abandoned call ended: "asked" or "killed"
        self.last_runtime: Any = None                # Claude Code's process id in that call, when it had started
        self.gone = True                             # whether everything of the last killed adapter was seen gone

    def start(self) -> None:
        if self.process is not None and self.process.poll() is None:
            return
        self.kill()                                  # a dead one: what it left is removed
        python = os.environ.get("FREEHAND_CLAUDE_PYTHON") or sys.executable
        try:
            proc = subprocess.Popen(pylaunch.module_command("freehand.claude_turn", python=python),
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                    text=True, encoding="utf-8", env=adapter_env(),
                                    # Its own process group: what has to be killed is killed together.
                                    start_new_session=os.name != "nt")
        except OSError:
            raise ClaudeTurnError("Could not start the Claude Code adapter. " + INSTALL) from None
        self.process = proc
        atexit.register(self.close)
        events: Any = queue.Queue()
        self.events = events

        def read() -> None:
            try:
                for line in proc.stdout:
                    try:
                        events.put(json.loads(line))
                    except ValueError:
                        events.put({"error": "The Claude Code adapter sent an invalid response."})
                        return
            except (OSError, ValueError):
                pass
            finally:
                events.put({"error": "The Claude Code adapter stopped."})
        threading.Thread(target=read, name="freehand-claude", daemon=True).start()

    def request(self, operation: str, data: dict[str, Any], *, timeout: float = 300,
                notify: Callable[[dict[str, Any]], Any] | None = None,
                check: Callable[[], Any] | None = None) -> Any:
        with self.lock:
            self.interrupted.clear()
            self.start()
            self.sequence += 1
            number = self.sequence
            try:
                proc, events = self.process, self.events
                payload = json.dumps({"operation": operation, "id": number, **data}) + "\n"

                def write() -> None:
                    with self.writing:
                        try:
                            proc.stdin.write(payload)
                            proc.stdin.flush()
                        except (OSError, ValueError):
                            events.put({"error": "Could not send the request to the Claude Code adapter."})
                # A large transcript must not block the person's stop while it is written.
                threading.Thread(target=write, name="freehand-claude-write", daemon=True).start()
                deadline = time.monotonic() + timeout
                while True:
                    if check:
                        check()
                    if self.interrupted.is_set():
                        raise ClaudeTurnError("The call to Claude Code was stopped.", 0)
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise ClaudeTurnError("Claude Code timed out.", 0)
                    try:
                        message = events.get(timeout=min(remaining, 0.1))
                    except queue.Empty:
                        continue
                    if not isinstance(message, dict):
                        raise ClaudeTurnError("The Claude Code adapter sent an invalid response.", 0)
                    if message.get("id") not in (None, number):
                        continue                            # of a call that was stopped
                    if "swept" in message:
                        if notify:
                            notify(message)
                        continue
                    if "runtime" in message:
                        self.runtime = message["runtime"]
                        continue
                    if "error" in message:
                        # No status: no answer came at all (the adapter or Claude Code stopped, or never started).
                        error = ClaudeTurnError(str(message["error"]), int(message.get("status") or 0))
                        error.answered = "status" in message         # said by the adapter, which is still usable
                        error.plan = message.get("plan") or {}
                        raise error
                    if "result" in message:
                        return message["result"]
                    if message.get("stopped"):
                        raise ClaudeTurnError("The Claude Code adapter stopped the call.", 0)
                    deadline = time.monotonic() + timeout       # the reply is arriving
                    if notify:
                        notify(message)
            except BaseException as exc:
                if not getattr(exc, "answered", False):
                    # Whatever was in flight is abandoned: no reply of it may be used later.
                    self.abandon(number)
                raise
            finally:
                self.runtime = None

    def abandon(self, number: int) -> None:
        """Stop the call in flight. The adapter is asked first: it has Claude Code drop the request and leave,
        removes the session file, says so, and stays for the next call. One that does not answer in time is killed
        with everything it started, and what it left behind is removed."""
        proc, events, runtime = self.process, self.events, self.runtime
        self.last_runtime = runtime
        try:
            asked = False
            if proc is not None and proc.poll() is None and self.writing.acquire(timeout=2):
                try:
                    proc.stdin.write(json.dumps({"operation": "stop", "id": number}) + "\n")
                    proc.stdin.flush()
                    asked = True
                except (OSError, ValueError):
                    pass
                finally:
                    self.writing.release()
            deadline = time.monotonic() + STOP_WAIT
            while asked and time.monotonic() < deadline:
                try:
                    message = events.get(timeout=0.1)
                except queue.Empty:
                    if proc.poll() is not None:
                        break
                    continue
                if not isinstance(message, dict) or ("error" in message and "id" not in message):
                    break                                   # the adapter is gone, or what it says cannot be read
                if message.get("id") == number and "runtime" in message:
                    runtime = self.last_runtime = message["runtime"]
                if message.get("id") == number and message.get("stopped"):
                    # Its word, and a look of Freehand's own: the process it named is no longer there.
                    if not alive(runtime):
                        self.last_stop = "asked"
                        return
                    break
        except BaseException:
            self.kill()
            self.last_stop = "killed"
            raise
        self.kill()
        self.last_stop = "killed"

    def signal(self, proc: Any, number: int) -> None:
        try:
            if os.name == "nt":
                proc.kill() if number == signal.SIGKILL else proc.terminate()
            else:
                os.killpg(proc.pid, number)
        except OSError:
            pass

    def kill(self) -> None:
        """Stop the adapter and everything it started, in whatever state they are, and remove what they left."""
        proc, self.process = self.process, None
        if proc is None:
            return
        atexit.unregister(self.close)
        try:
            if proc.poll() is None:
                # Told to terminate, the adapter stops its call and tidies up, and Claude Code leaves in its own way.
                self.signal(proc, signal.SIGTERM)
                try:
                    proc.wait(timeout=LEAVE_WAIT)
                except subprocess.TimeoutExpired:
                    pass
            self.signal(proc, getattr(signal, "SIGKILL", signal.SIGTERM))     # whatever of the group is still there
            proc.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            pass
        self.gone = self.confirm(proc)
        for pipe in (proc.stdin, proc.stdout):
            try:
                if pipe:
                    pipe.close()
            except (OSError, ValueError):
                pass
        self.sweep()

    def confirm(self, proc: Any) -> bool:
        """Whether the adapter and every process of its group are gone."""
        if os.name == "nt":
            return proc.poll() is not None
        deadline = time.monotonic() + 2
        while True:
            try:
                os.killpg(proc.pid, 0)
            except ProcessLookupError:
                return proc.poll() is not None
            except OSError:
                pass
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.02)

    def sweep(self) -> list[Any]:
        """Have a fresh adapter remove the session files a killed one left in Claude Code's directory. Only the ones
        Freehand's own records name, and only while they are still what was written: docs/claude-agent.md."""
        try:
            if not any(pathlib.Path(records_dir()).glob("*.json")):
                return []
            python = os.environ.get("FREEHAND_CLAUDE_PYTHON") or sys.executable
            out = subprocess.run(pylaunch.module_command("freehand.claude_turn", "sweep", python=python),
                                 stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8",
                                 timeout=60, env=adapter_env())
            return list(json.loads(out.stdout.strip().splitlines()[-1]).get("swept") or [])
        except (OSError, ValueError, IndexError, AttributeError, subprocess.SubprocessError):
            return []

    def close(self) -> None:
        """End the adapter. Between calls its input is closed and it leaves by itself. During a call (the person's
        stop reaches here from another thread) the call is told to stop, which it does in its own thread: Claude Code
        is asked to leave, and the adapter stays."""
        if not self.lock.acquire(blocking=False):
            self.interrupted.set()
            return
        try:
            proc = self.process
            if proc is None:
                return
            try:
                if proc.poll() is None and proc.stdin:
                    proc.stdin.close()
                proc.wait(timeout=LEAVE_WAIT)
            except (OSError, ValueError, subprocess.TimeoutExpired):
                pass
            self.kill()
        finally:
            self.lock.release()


def swept_notes(swept: Any) -> list[str]:
    """What a sweep did, in words for the person: their own Claude Code directory is where it happened."""
    found = [entry for entry in swept or [] if isinstance(entry, dict)]
    left = [entry for entry in found if not entry.get("removed") and entry.get("why") != ALREADY_GONE]
    counts = ((sum(1 for entry in found if entry.get("stopped")), STOPPED),
              (sum(1 for entry in found if entry.get("removed")), SWEPT),
              (sum(1 for entry in left if entry.get("why") == RUNNING), STILL_RUNNING),
              (sum(1 for entry in left if entry.get("why") != RUNNING), KEPT))
    return [said.format(count=count) for count, said in counts if count]


TIDIED = False       # whether this process has looked for what an earlier Freehand left behind


def tidy(log: Callable[[str], Any] | None = None) -> Any:
    """Once in a process, whichever provider is in use: remove what a Freehand that was killed during a call through
    Claude Code left behind (a session file in Claude Code's directory, and a Claude Code still at its request).
    Otherwise that would wait for the next use of this provider, which may never come. Nothing is started, and no
    folder is made, unless a record of such a file exists. Returns the thread that does it, if one was started."""
    global TIDIED
    if TIDIED:
        return None
    TIDIED = True
    try:
        home = pathlib.Path(os.environ.get("FREEHAND_HOME") or (pathlib.Path.home() / ".freehand"))
        if not any((home / "claude-agent-records").glob("*.json")):
            return None
    except OSError:
        return None

    def work() -> None:
        try:
            for said in swept_notes(Bridge().sweep()):
                if log:
                    log(said)
        except Exception:  # noqa: BLE001  (housekeeping never stops a session)
            pass
    thread = threading.Thread(target=work, name="freehand-claude-tidy", daemon=True)
    thread.start()
    return thread


KINDS = {"five_hour": " (the five-hour window)", "seven_day": " (the weekly limit)",
         "seven_day_opus": " (the weekly limit for Opus)", "seven_day_sonnet": " (the weekly limit for Sonnet)",
         "overage": " (extra usage)"}
# The windows that count one family of models only, by the family their name carries. Every other window counts every
# model, and so does a name Claude Code may add later: nothing is assumed to be free of a limit.
FAMILIES = {"seven_day_opus": "Opus", "seven_day_sonnet": "Sonnet"}
ROW = "model:"       # before the name of a limit Claude Code keeps for one model, as in "model:Fable"


def kind(name: Any) -> str:
    """A limit's name, in words where Freehand knows them and as Claude Code gave it otherwise."""
    name = "" if name is None else str(name)
    if name.startswith(ROW):
        return f" (the limit for {name[len(ROW):]})"
    plain = re.sub(r"[^A-Za-z0-9_ .-]", "", name)[:40]
    return KINDS.get(name) or (f" ({plain})" if plain else "")


def names(label: Any, model: Any) -> bool:
    """Whether a limit Claude Code keeps for some models only counts a request to this model. The label is Claude
    Code's own: the family in a window's name ("Opus") or the name it shows for one model ("Fable"). Every word and
    number of it has to be in the model's identifier, as often as the label has it: "Opus" names claude-opus-5-5,
    and "Opus 5.5" names neither claude-opus-4-1 nor claude-opus-5-0. When either says nothing that can be compared,
    the limit is taken to count the request."""
    have = re.findall(r"[a-z]+|\d+", str(model or "").lower())
    want = [word for word in re.findall(r"[a-z]+|\d+", str(label or "").lower()) if word != "claude"]
    return not have or not want or all(have.count(word) >= want.count(word) for word in set(want))


def counts(name: Any, model: Any) -> bool:
    """Whether the limit of this name counts a request to this model."""
    name = "" if name is None else str(name)
    if name.startswith(ROW):
        return names(name[len(ROW):], model)
    return names(FAMILIES[name], model) if name in FAMILIES else True


def moment(value: Any) -> float | None:
    """A time Claude Code gave, as seconds since the epoch: it gives numbers in one place and ISO 8601 in another."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if value > 0 else None
    if not isinstance(value, str):
        return None
    try:
        # Python 3.9 reads neither "Z" nor fractions of other than three or six digits.
        text = re.sub(r"\.\d+", "", value.strip().replace("Z", "+00:00"))
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return (parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)).timestamp()


def full_window(plan: Any, model: Any = None) -> tuple[str, float | None] | None:
    """The limit that counts a request to this model and that Claude Code's usage report shows as used up, with when
    it resets; None when it shows none. A limit for other models is not one: a full week of Opus refuses nothing to
    Haiku. Of several, the one that resets last: until then the plan refuses, or extra usage pays. With no model
    named, every limit is taken to count."""
    if not isinstance(plan, dict):
        return None
    windows = plan.get("windows") if isinstance(plan.get("windows"), dict) else {}
    rows = plan.get("models") if isinstance(plan.get("models"), list) else []
    seen = list(windows.items()) + [(ROW + row["name"], row) for row in rows
                                    if isinstance(row, dict) and isinstance(row.get("name"), str)]
    full = [(name, moment(window.get("resets"))) for name, window in seen
            if isinstance(window, dict) and isinstance(window.get("used"), (int, float))
            and not isinstance(window["used"], bool) and window["used"] >= 100 and counts(name, model)]
    if not full:
        return None
    return max(full, key=lambda item: float("inf") if item[1] is None else item[1])


def at(resets: Any) -> str:
    when = moment(resets)
    return time.strftime(" at %H:%M on %Y-%m-%d", time.localtime(when)) if when else ""


def plan_limit(plan: Any, status: Any = None, model: Any = None) -> str | None:
    """What to tell the person when the plan refused the request: Claude Code said so on its stream, or the service
    answered 429 while Claude Code's usage report shows a limit that counts this model used up. None when neither is
    so: a 429 beside a full limit for other models is an ordinary 429."""
    if not isinstance(plan, dict):
        return None
    full = full_window(plan, model)
    if plan.get("status") == "rejected":
        # Its own word about this very request; the report says which limit only when the stream does not.
        said, resets = plan.get("rateLimitType"), plan.get("resetsAt")
        if said is None and full:
            said, resets = full
    elif status == 429 and full:
        said, resets = full
    else:
        return None
    when = at(resets)
    return PLAN_LIMIT.format(kind=kind(said), when="; Claude Code says it resets" + when if when else "")


def models(cfg: Any, timeout: float = 60) -> dict[str, Any]:
    """The models Claude Code itself offers the account it is signed in with, as its own start-up message lists them:
    no model request is made, and nothing is added to what it says. For the sign-in only; with a key, Anthropic's API
    lists the models."""
    if route(cfg) != SIGN_IN:
        raise ClaudeTurnError("Claude Code lists its models for its own sign-in only.")
    if os.environ.get(SIGN_IN_SWITCH) != "1":
        raise ClaudeTurnError(SIGN_IN_OFF)
    bridge = Bridge()
    try:
        return bridge.request("models", {"sign_in": True, "workdir": cfg.get("workdir"),
                                         "claude_config_dir": os.environ.get("CLAUDE_CONFIG_DIR") or None,
                                         "approved_version": approved_version()},
                              timeout=timeout)
    finally:
        bridge.close()


def results_last(messages: list[dict[str, Any]]) -> bool:
    """Whether the request ends with tool results and no text after them."""
    content = messages[-1].get("content") if messages else None
    return (isinstance(content, list) and bool(content)
            and all(isinstance(b, dict) and b.get("type") == "tool_result" for b in content))


# The note Freehand adds right after the items of an edited transcript (agent.load_transcript_if_edited).
EDITED = re.compile(r"^\[harness\] loaded your edited transcript\.json \((\d+) -> (\d+) items", re.M)


def viewed_in_results(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """*messages* with the pictures the model put into its transcript inside the tool result they came with.

    After a last turn with loose pictures Claude Code adds a line of its own for each ("[Image: source: ...]", under a
    new path every call), puts its one cache mark after them, and leaves them out of the next request. What was cached
    is then never read again, and a few such pictures put the entry before it out of the API's reach (20 blocks), so
    the whole conversation is written again at the cache-write price. Pictures in a tool result get no such line.

    Only messages that the edit appended are moved: the note after them says how many there are. A picture the person
    sends comes after that note and stays theirs. An error result may hold text only, so it is passed over."""
    out: list[dict[str, Any]] = []
    for message in messages:
        content = message.get("content")
        said = content if isinstance(content, str) else "\n".join(
            str(b.get("text")) for b in content or [] if isinstance(b, dict) and b.get("type") == "text")
        note = EDITED.search(said) if message.get("role") != "assistant" else None
        start = len(out)
        while note and len(out) - start < int(note[2]) - int(note[1]) and start and shows_picture(out[start - 1]):
            start -= 1
        if start < len(out):
            put_in_result(out, start)
        out.append(message)
    return out


def shows_picture(message: dict[str, Any]) -> bool:
    """Whether a user message holds pictures, with or without text, and nothing else."""
    content = message.get("content")
    kinds = {b.get("type") if isinstance(b, dict) else None for b in content} if isinstance(content, list) else set()
    return message.get("role") == "user" and "image" in kinds and kinds <= {"image", "text"}


def put_in_result(out: list[dict[str, Any]], start: int) -> None:
    """Move the blocks of the messages from *start* on into the last tool result of the same turn that can hold them;
    without one they stay. The transcript's own messages are not changed."""
    for i in range(start - 1, -1, -1):
        content = out[i].get("content")
        if out[i].get("role") == "assistant":
            return
        for j in range(len(content) - 1 if isinstance(content, list) else -1, -1, -1):
            block = content[j]
            if not isinstance(block, dict) or block.get("type") != "tool_result" or block.get("is_error"):
                continue
            held = block.get("content")
            held = ([{"type": "text", "text": held}] if held else []) if isinstance(held, str) else list(held or [])
            held += [b for message in out[start:] for b in message["content"]]
            out[i] = dict(out[i], content=content[:j] + [dict(block, content=held)] + content[j + 1:])
            del out[start:]
            return


def plan_snapshot(plan: Any) -> dict[str, Any] | None:
    """How full the Claude plan's windows are, as Claude Code said with a reply on its own sign-in: the five-hour window
    and the week (percent used and when each resets), each limit it keeps for one model (by the name it shows), and
    whether extra usage is on. Kept with each model call, so a session shows how much of the plan it used. None when
    Claude Code said nothing of the plan (the key route)."""
    if not isinstance(plan, dict):
        return None
    windows = {name: w for name, w in (plan.get("windows") or {}).items() if isinstance(w, dict) and "used" in w}
    models = [m for m in (plan.get("models") or []) if isinstance(m, dict) and m.get("name") and "used" in m]
    if not windows and not models:
        return None
    out: dict[str, Any] = {"windows": windows}
    if models:
        out["models"] = models
    if isinstance(plan.get("extraUsageEnabled"), bool):
        out["extra_usage"] = plan["extraUsageEnabled"]
    return out


class ClaudeTurn(providers.Anthropic):
    """The Anthropic provider's transcript, tools and request; Claude Code's runtime as the way to the model."""

    def __init__(self) -> None:
        self.bridge: Any = None
        self.plan: dict[str, Any] = {}           # the plan's state as Claude Code last reported it (sign-in only)
        self.extra_usage = False                 # a reply was billed beyond the plan
        self.extra_usage_until: Any = None       # when Claude Code said that plan window ends, if it said
        self.extra_usage_limit: Any = None       # which limit that was, as Claude Code named it, if it named one
        self.extra_usage_model: Any = None       # and the model that reply was asked of
        self.reported: dict[str, Any] = {}       # its last usage report: how full each limit is, extra usage on or off
        self.warned: set[str] = set()            # approved, untested Claude Code versions already said to be in use

    def close(self) -> None:
        if self.bridge is not None:
            self.bridge.close()

    def body(self, agent: Any) -> dict[str, Any]:
        """The request as the Anthropic provider would send it, less what Claude Code does not let a host decide."""
        cfg = agent.cfg
        params = self.params(agent)
        unsupported = [name for name in ("request_extra", "gateway", "accounts") if cfg.get(name)]
        if "tool_choice" in params:
            unsupported.append("parallel_tool_calls")
        named = cfg.get("provider") == providers.CLAUDE_AGENT
        if cfg.get("auth") not in (None, "auto", "api_key") + ((SIGN_IN_AUTH,) if named else ()):
            unsupported.append("auth")
        if unsupported:
            raise providers.HTTPStatusError(400, "Claude Code has no way to apply these settings, so they cannot be "
                                            "used with the claude-agent provider: " + ", ".join(unsupported) + ".")
        # Claude Code takes no mid-conversation system message from a transcript; such a note goes as user text, as
        # it does for every model that takes none.
        messages = viewed_in_results([dict(m, role="user") if m.get("role") == "system" else m
                                      for m in params["messages"]])
        if results_last(messages):
            raise providers.HTTPStatusError(400, RESULTS_LAST)
        return {"model": params["model"], "system": params["system"], "messages": messages,
                "tools": [{"name": t["name"], "description": t["description"], "input_schema": t["input_schema"]}
                          for t in params["tools"]],
                "max_tokens": params["max_tokens"], "thinking": params.get("thinking"),
                "effort": (params.get("output_config") or {}).get("effort"), "workdir": cfg.get("workdir")}

    def connection(self, agent: Any, token: str | None, kind: str) -> dict[str, Any]:
        """Who signs the request and where it goes. One route or the other, by the setting alone: a route that cannot
        be used is an error, never a reason to take the other one."""
        chosen = route(agent.cfg)
        base = str(agent.cfg.get("api_base") or self.api_base).rstrip("/")
        try:
            # The adapter compares it with what the executable says before anything is started.
            approved = {"approved_version": approved_version()}
        except ClaudeTurnError as exc:
            raise providers.HTTPStatusError(400, str(exc)) from None
        if chosen == SIGN_IN:
            if os.environ.get(SIGN_IN_SWITCH) != "1":
                raise providers.HTTPStatusError(400, SIGN_IN_OFF)
            if base != self.api_base:
                raise providers.HTTPStatusError(400, SIGN_IN_ADDRESS)
            held = self.held(agent.cfg.get("model"))
            if held and os.environ.get(EXTRA_USAGE_SWITCH) != "1":
                raise providers.HTTPStatusError(400, held)
            # No key and no address. The directory is the person's own Claude Code's, where its sign-in is: only the
            # name their shell gives it is passed on, and Claude Code finds the rest itself.
            return {"sign_in": True, "claude_config_dir": os.environ.get("CLAUDE_CONFIG_DIR") or None, **approved}
        if not token or kind != "api_key":
            # Freehand's own words about where a key comes from follow this in what the person reads.
            env = providers.key_env(agent.cfg, self)
            message = (f"No key was found in {env}. " if env else "") + NO_SIGN_IN
            raise providers.HTTPStatusError(401, json.dumps({"error": {"type": "authentication_error",
                                                                       "message": message}}))
        return {"key": token, "api_base": None if base == self.api_base else base, "config_dir": config_dir(),
                **approved}

    def held(self, model: Any) -> str | None:
        """Why a request to this model is not sent without the person's word: extra usage paid for a reply, or would
        pay for the next one. Only a limit that counts this model holds it: with the week of Opus used up, a request
        to another model is the plan's as before."""
        if self.extra_usage:
            ends = self.extra_usage_until
            if isinstance(ends, (int, float)) and not isinstance(ends, bool) and time.time() >= ends:
                self.extra_usage = False             # the window it was billed beyond has ended
            elif model == self.extra_usage_model or counts(self.extra_usage_limit, model):
                named = self.extra_usage_limit if self.extra_usage_limit in FAMILIES else None
                return EXTRA_USAGE_STOP.format(kind=kind(named))
        if self.reported.get("extraUsageEnabled") is True or self.reported.get("overageEnabled") is True:
            # Before the request and not after it: with the limit reached and extra usage on, this request is the one
            # extra usage would pay for. With extra usage off the plan refuses it, which costs nothing.
            full = full_window(self.reported, model)
            if full and (full[1] is None or time.time() < full[1]):
                return EXTRA_USAGE_NEXT.format(kind=kind(full[0]), when=at(full[1]))
        return None

    def send(self, agent: Any, token: str | None, kind: str) -> dict[str, Any]:
        body = self.body(agent)
        # Beside the request, never in it: the request is what the call trace keeps.
        connection = self.connection(agent, token, kind)
        agent.sending(body, "messages")
        agent._last_transport = "claude-agent-sdk"
        agent._last_wire = None                    # a prompt-cache keep-alive would be a request beside the runtime
        if self.bridge is None:
            self.bridge = Bridge()
        agent._resp = self.bridge

        def notify(message: dict[str, Any]) -> None:
            if message.get("event"):
                agent._response_started = True
                agent._on_stream(message["event"], message.get("data") or {})
            elif message.get("swept"):
                for said in swept_notes(message["swept"]):
                    agent.log(said)
        try:
            data = self.bridge.request("call", {**body, **connection}, timeout=providers.response_timeout(agent),
                                       notify=notify, check=agent._check_cancel)
        except ClaudeTurnError as exc:
            agent._check_cancel()
            if connection.get("sign_in") and getattr(exc, "plan", None):
                self.plan = exc.plan                 # what Claude Code knew of the plan when it failed
                if any(name in exc.plan for name in ("windows", "models", "extraUsageEnabled")):
                    self.reported = exc.plan         # a newer usage report; an error without one unsays nothing
            limit = plan_limit(getattr(exc, "plan", None), exc.status, body.get("model"))
            if limit and connection.get("sign_in"):
                # The plan's limit is no passing fault: trying again sends the same request to the same refusal.
                raise providers.HTTPStatusError(400, limit) from None
            if exc.status == 401 and connection.get("sign_in"):
                # Freehand's words for a 401 are about an API key, and there is none on this route.
                raise providers.HTTPStatusError(400, SIGN_IN_REFUSED.format(detail=str(exc))) from None
            if exc.status:
                # Freehand's own rules decide what is tried again: Claude Code is told to retry nothing.
                raise providers.HTTPStatusError(exc.status, str(exc)) from None
            raise providers.StreamInterrupted(str(exc)) from None
        finally:
            agent._resp = None
        plan = data.get("plan") or {}
        self.plan = self.reported = plan
        if plan.get("isUsingOverage") or plan.get("overageInUse") or plan.get("rateLimitType") == "overage":
            # The account's own setting, and not Freehand's to turn off: said at once, and nothing that the same
            # limit counts follows it unasked.
            self.extra_usage, self.extra_usage_until = True, plan.get("resetsAt")
            self.extra_usage_limit, self.extra_usage_model = plan.get("rateLimitType"), body.get("model")
            agent.log(EXTRA_USAGE)
        elif body.get("model") == self.extra_usage_model or counts(self.extra_usage_limit, body.get("model")):
            # A reply that limit counts, within the plan again. One to another model says nothing about it.
            self.extra_usage = False
        version = str(data.get("runtime_version") or "")
        if data.get("runtime_tested") is False and version not in self.warned:
            # The adapter let it answer because the person approved this very version: said once, so that a session's
            # log shows which replies came from a Claude Code the checks were not run against.
            self.warned.add(version)
            agent.log(UNTESTED.format(version=version))
        stop = data.get("stop_reason")
        details = {"reason": stop}
        usage = self.usage(data)
        snapshot = plan_snapshot(plan)
        if snapshot:
            usage["claude_plan"] = snapshot              # how full the plan's windows were after this call (agent.account)
        return {"output": data.get("content") or [], "model": data.get("model"), "stop_reason": stop,
                "status": "incomplete" if stop in ("max_tokens", "model_context_window_exceeded") else "completed",
                "incomplete_details": details if stop in ("max_tokens", "refusal", "model_context_window_exceeded")
                else None,
                "refusal": {"type": "refusal"} if stop == "refusal" else None,
                "input_transformations": None, "usage": usage}
