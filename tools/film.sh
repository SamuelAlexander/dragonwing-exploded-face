#!/bin/bash
# The film in full quality, rendered in three parts at once:  tools/film.sh out.mp4 [more render.mjs options]
set -eu
out=$1; shift; d=$(mktemp -d); end=${END:-21.3}; a=$(echo "$end/3" | bc -l | xargs printf %.1f); b=$(echo "2*$end/3" | bc -l | xargs printf %.1f)
i=0; for r in "0 $a" "$a $b" "$b $end"; do i=$((i+1)); set -- "$@"; f=${r% *}; t=${r#* }; node tools/render.mjs "$d/$i.mp4" --from "$f" --to "$t" "$@" > "$d/$i.log" 2>&1 & done
fail=0; for p in $(jobs -p); do wait "$p" || fail=1; done; [ $fail = 0 ] || { cat "$d"/*.log; exit 1; }
printf "file '%s'\n" "$d/1.mp4" "$d/2.mp4" "$d/3.mp4" > "$d/list"; ffmpeg -v error -y -f concat -safe 0 -i "$d/list" -c copy -movflags +faststart "$out"
rm -r "$d"; ffprobe -v error -show_entries format=duration,size -of default=nw=1 "$out"
