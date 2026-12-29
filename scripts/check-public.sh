#!/usr/bin/env bash
# Fails if anything that must not be published is in the repository.
# Optional: MOWA_PRIVATE_TERMS=/path/to/file adds terms, one per line, that must not appear.
# Keep that file outside this repository.
# --release also checks every commit, commit messages and the packages in dist/.
set -euo pipefail
cd "$(dirname "$0")/.."

fail=0
err() { echo "FAIL: $*" >&2; fail=1; }
# Tracked files, and new ones that are not ignored.
mapfile -t files < <( (git ls-files; git ls-files --others --exclude-standard) | sort -u)
# Without the ones deleted since the last commit: grep fails on a missing file even when it finds a match.
for i in "${!files[@]}"; do [ -e "${files[$i]}" ] || unset "files[$i]"; done
[ "${#files[@]}" -gt 0 ] || { echo "FAIL: no files found" >&2; exit 1; }

for d in python/*; do
  for f in LICENSE NOTICE; do cmp -s "$f" "$d/$f" || err "$d/$f is missing or differs from ./$f"; done
done
for f in "${files[@]}"; do
  case "$f" in *PRIVATE*|*.bak*|*.pem|*.key|*.keys|*.db|.env*|*/.env*) err "must not be published: $f" ;; esac
done
# Private keys, common token formats, passwords in URLs, and local paths.
secrets='-----BEGIN [A-Z ]*PRIVATE KEY|\b(gh[pousr]_|github_pat_|npm_|pypi-|glpat-|xox[abprs]-|sk-|lsv2_)[A-Za-z0-9_-]{16,}|\bAKIA[0-9A-Z]{16}|\beyJ[A-Za-z0-9_-]{10,}\.eyJ|[a-z]+://[^/@: ]+:[^/@ ]+@|(/home|/mnt|/media)/[a-z]'
terms=$(mktemp); found=$(mktemp); trap 'rm -rf "$terms" "$found" "${unpacked:-}"' EXIT
if [ -n "${MOWA_PRIVATE_TERMS:-}" ]; then
  [ -s "$MOWA_PRIVATE_TERMS" ] || err "MOWA_PRIVATE_TERMS is missing or empty"
  grep -v '^$' "$MOWA_PRIVATE_TERMS" > "$terms" || true
fi
# scan <what> <allowed lines> <grep command...>: adds the patterns, and fails on a match or a grep error.
scan() {
  local what="$1" allowed="$2" status; shift 2
  "$@" -nIE -e "$secrets" "${paths[@]}" > "$found" && status=0 || status=$?
  [ "$status" -le 1 ] || err "could not scan $what"
  if grep -vE "$allowed" "$found"; then err "secret or local path in $what"; fi
  if [ -s "$terms" ]; then
    "$@" -nIiF -f "$terms" "${paths[@]}" > "$found" && status=0 || status=$?
    [ "$status" -le 1 ] || err "could not scan $what"
    if [ -s "$found" ]; then cat "$found"; err "private term in $what"; fi
  fi
}
# This script holds the patterns, and one test uses a URL with a made-up password.
ours='(^|:)(scripts/check-public\.sh|tests/client/test_client\.py):[0-9]+:.*(-----BEGIN|/home\||user:|/mnt)'
paths=(-- "${files[@]}")
scan "the files" "$ours" grep -H

if [ "${1:-}" = "--release" ]; then
  mapfile -t commits < <(git rev-list --all)
  paths=("${commits[@]}" --)
  scan "the history" "$ours" git grep
  # GitHub commits merges made on its website as noreply@github.com.
  if git log --all --format='%ae%n%ce' | grep -vE '(@users\.noreply\.github\.com|^noreply@github\.com)$'; then err "author email in the history"; fi
  # A sign-off may name a GitHub noreply address, or be Dependabot's own, and no other.
  signoff='^Signed-off-by: ([^<>]+ <[^<> ]+@users\.noreply\.github\.com>|dependabot\[bot\] <support@github\.com>)$'
  git log --all --format='%an %cn%n%B' | grep -vE "$signoff" > "$found.log"
  if grep -i '^Signed-off-by:' "$found.log"; then err "personal email in a sign-off"; fi
  paths=("$found.log"); scan "commit messages" '^$' grep -H; rm -f "$found.log"
  unpacked=$(mktemp -d); packages=(dist/*.whl dist/*.tar.gz)
  for p in "${packages[@]}"; do
    [ -e "$p" ] || { err "no packages in dist/"; break; }
    mkdir "$unpacked/$(basename "$p")"
    case "$p" in *.whl) python3 -m zipfile -e "$p" "$unpacked/$(basename "$p")" ;; *) tar -xzf "$p" -C "$unpacked/$(basename "$p")" ;; esac
  done
  paths=("$unpacked"); scan "the packages" '^$' grep -rH
fi
[ "$fail" -eq 0 ] && echo "Public check passed (${#files[@]} files)."
exit "$fail"
