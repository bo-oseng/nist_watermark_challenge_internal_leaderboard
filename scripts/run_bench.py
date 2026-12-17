"""Build a NIST submission and evaluate it, evaluate an existing run, or evaluate an external submission.

  * embed + eval:          --tag T (or --out_dir D) with --adapter (a full adapter, e.g. adapters/embed_template.py)
  * eval of our run only:  --tag T --reuse_embedded
  * external submission:   --submission_dir DIR --adapter my_decoder.py:MyDecoder  (no embedding)

--payload_lengths 256 embeds only the 256-bit topics; with --submission_dir it evaluates only those topics.

If scripts/attack_fingerprint.py is present, it first checks that this machine's attacks match the reference
fingerprint (--skip_fingerprint turns the check off). This kit does not ship it, so the check is skipped.
"""

import argparse
from pathlib import Path
import subprocess
import sys

from embed_submission import adapter_class, add_embed_args, add_shared_args, output_dir
from eval_submission import add_eval_args, add_submission_args
from resources import resolve_resources

SCRIPTS = Path(__file__).resolve().parent
FINGERPRINT_SCRIPT = SCRIPTS / "attack_fingerprint.py"


def check_fingerprint(args: argparse.Namespace) -> None:
    """Stop when this machine's attacks differ from the reference (exit 0 match, 1 mismatch, 2 no file)."""
    if args.skip_fingerprint:
        print("[fingerprint] skipped (--skip_fingerprint)", flush=True)
        return
    if not FINGERPRINT_SCRIPT.is_file():
        print("[fingerprint] skipped: scripts/attack_fingerprint.py is not in this kit", flush=True)
        return
    if args.custom_val_dir is not None:
        print("[fingerprint] WARNING: --custom_val_dir has no reference fingerprint; check skipped", flush=True)
        return
    command = [sys.executable, "-B", str(FINGERPRINT_SCRIPT), "verify",
               "--bench_root", str(args.bench_root), "--val_set", args.val_set, "--workers", str(args.workers)]
    if args.gpus:
        command.extend(("--gpus", ",".join(args.gpus)))
    print(f"[fingerprint] {' '.join(command)}", flush=True)
    code = subprocess.run(command).returncode
    if code == 0:
        print("[fingerprint] OK: attacks on this machine match the reference", flush=True)
    elif code == 1:
        sys.exit(
            "[fingerprint] MISMATCH: the attacks on this machine produce different images than on the reference "
            "server, so scores would not be comparable. Install the package versions listed in the fingerprint "
            "report (see README), or pass --skip_fingerprint to run anyway (do not compare those scores)."
        )
    elif code == 2:
        print(f"[fingerprint] WARNING: no fingerprint file for val_set {args.val_set!r}; attack outputs are NOT "
              "verified (copy fingerprint/ from the reference server)", flush=True)
    else:
        sys.exit(f"[fingerprint] the check itself failed (exit {code}). Fix it, or pass --skip_fingerprint.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_shared_args(parser)
    add_embed_args(parser)
    add_eval_args(parser)
    add_submission_args(parser)
    parser.add_argument("--reuse_embedded", action="store_true")
    parser.add_argument("--skip_fingerprint", action="store_true",
                        help="Do not run attack_fingerprint.py verify before evaluation")
    args = parser.parse_args()

    external = args.submission_dir is not None
    if external and args.reuse_embedded:
        parser.error("--submission_dir never embeds; drop --reuse_embedded")
    try:
        run_dir = None if external else output_dir(args)
        if not external and not args.reuse_embedded and not adapter_class(args).can_embed():
            parser.error("this adapter is decoder-only (no embed_image): embed with your own code, "
                         "then pass the NIST folder with --submission_dir DIR")
        # auto 값은 여기서 한 번만 정하고, 자식 프로세스(임베딩, fingerprint, 평가)에는 숫자로 넘긴다.
        resolve_resources(args)
    except (ValueError, RuntimeError, TypeError, FileNotFoundError) as exc:
        parser.error(str(exc))

    common = [
        "--bench_root", str(args.bench_root), "--device", args.device,
        "--dec_batch", str(args.dec_batch),
    ]
    if args.mode:
        common.extend(("--mode", args.mode))
    if args.gpus:
        common.extend(("--gpus", ",".join(args.gpus)))
    common.extend(("--adapter", args.adapter, "--adapter_kwargs", args.adapter_kwargs))
    lengths = ",".join(str(length) for length in args.payload_lengths) if args.payload_lengths else None

    check_fingerprint(args)

    if not external and not args.reuse_embedded:
        embed = [
            "--out_dir", str(run_dir), "--limit_imgs", str(args.limit_imgs),
            "--embed_threads", str(args.embed_threads),
        ]
        if lengths:
            embed.extend(("--payload_lengths", lengths))
        if args.tag:
            embed.extend(("--tag", args.tag))
        if args.custom_val_dir:
            embed.extend(("--custom_val_dir", str(args.custom_val_dir)))
        else:
            embed.extend(("--val_set", args.val_set))
        run_step("embedding", [sys.executable, "-B", str(SCRIPTS / "embed_submission.py"), *common, *embed])

    evaluate = [
        "--workers", str(args.workers), "--limit_settings", str(args.limit_settings),
        "--lookahead", str(args.lookahead),
    ]
    if external:
        # Topics and team metadata come from the submission. --payload_lengths (if given) keeps only those lengths.
        evaluate.extend(("--submission_dir", str(args.submission_dir)))
        if lengths:
            evaluate.extend(("--payload_lengths", lengths))
        if args.out_dir is not None:
            evaluate.extend(("--out_dir", str(args.out_dir)))
        elif args.tag:
            evaluate.extend(("--tag", args.tag))
        if args.custom_val_dir:
            evaluate.extend(("--custom_val_dir", str(args.custom_val_dir)))
        else:
            evaluate.extend(("--val_set", args.val_set))
        if args.limit_imgs:
            evaluate.extend(("--limit_imgs", str(args.limit_imgs)))
    else:
        evaluate.extend(("--run_dir", str(run_dir)))
    for flag in ("skip_fidelity", "skip_validator", "skip_score"):
        if getattr(args, flag):
            evaluate.append(f"--{flag}")
    run_step("evaluation", [sys.executable, "-B", str(SCRIPTS / "eval_submission.py"), *common, *evaluate])


def run_step(name: str, command: list[str]) -> None:
    """Run one stage; on failure stop with one line (the stage already printed its own error above)."""
    code = subprocess.run(command).returncode
    if code:
        sys.exit(f"run_bench.py: {name} stopped (exit {code}). The reason is printed above.")


if __name__ == "__main__":
    main()
