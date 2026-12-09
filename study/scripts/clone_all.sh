#!/bin/bash
cut -f1,2 /tmp/study/gitlab_sample.tsv | xargs -P 24 -n 2 sh -c '[ -d /tmp/corpus/gitlab/$0 ] || /tmp/study/fetch_repo.sh "$1" /tmp/corpus/gitlab/$0 >/dev/null 2>&1; echo done' | awk 'NR%250==0{print NR; fflush()}'
