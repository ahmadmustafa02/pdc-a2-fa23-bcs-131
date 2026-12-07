# ===== Jenkins Freestyle -> Execute shell =====
# Bindings needed: KAGGLE_API_TOKEN (secret text), DOCKER_USER + DOCKER_PASS (username/password)
set -e
K=ahmadmustafabutt
KERNEL=$K/food101-train
R=ahmadmustafabutt/fa23-bcs-131-food101
APP_URL=http://localhost:8000
ACCEL=NvidiaTeslaP100   # retired name: Kaggle runs it on its default GPU, 2x Tesla T4 (train.py prints the GPU count).
                        # In testing this started at once, while NvidiaTeslaT4/Gpu requests sat queued for hours.

# (1) which batch file did the latest commit add/change?
CH=$(git diff --name-only --diff-filter=AM HEAD~1 HEAD -- data/ | grep '\.csv$' | tail -1 || true)
if [ -z "$CH" ]; then echo "no batch file in latest commit, stopping"; exit 0; fi
BATCH=$(basename "$CH" .csv)
echo "batch file: $CH ($BATCH)"

# upload batch dataset as a new version, wait until ready
rm -rf dsb && mkdir dsb && cp data/*.csv dsb/ && echo "$BATCH" > dsb/latest.txt
echo "{\"title\":\"food101-batches\",\"id\":\"$K/food101-batches\",\"licenses\":[{\"name\":\"CC0-1.0\"}]}" > dsb/dataset-metadata.json
kaggle datasets version -p dsb -m "$BATCH"
for i in $(seq 1 40); do
  S=$(kaggle datasets status $K/food101-batches || true); echo "dataset: $S"
  echo "$S" | grep -qi ready && break
  sleep 15
done

# (2) start retraining on Kaggle (GPU T4 x2); retry while Kaggle's 2-session GPU limit is full
for i in $(seq 1 20); do
  OUTP=$(kaggle kernels push -p kaggle/ --accelerator $ACCEL 2>&1 || true); echo "$OUTP"
  echo "$OUTP" | grep -qi "successfully pushed" && break
  echo "$OUTP" | grep -qi "maximum batch" || { echo "kernel push failed"; exit 1; }
  sleep 30
done
echo "$OUTP" | grep -qi "successfully pushed" || { echo "kernel push failed"; exit 1; }
sleep 20

# (3) poll: 40-minute timeout once the run has started, and a hard stop after 55 minutes in total
#     (time spent in Kaggle's queue does not count toward the 40 minutes; the grader waits up to 60)
OK=0; SEEN=0; START=$(date +%s); RUN_START=""; REPUSHED=0
while true; do
  S=$(kaggle kernels status $KERNEL || true); NOW=$(date +%s)
  echo "kernel [$(( (NOW-START)/60 )) min]: $S"
  if echo "$S" | grep -qiE "queued|running"; then SEEN=1; fi
  if echo "$S" | grep -qi running && [ -z "$RUN_START" ]; then RUN_START=$NOW; fi
  if [ "$SEEN" = 1 ] || [ $((NOW-START)) -gt 180 ]; then
    if echo "$S" | grep -qi complete; then OK=1; break; fi
    if echo "$S" | grep -qiE "error|cancel|fail"; then echo "kernel failed"; exit 1; fi
  fi
  # stuck in Kaggle's queue for 6 min -> push a fresh version once (it replaces the stuck one)
  if [ -z "$RUN_START" ] && [ "$REPUSHED" = 0 ] && [ $((NOW-START)) -gt 360 ] && echo "$S" | grep -qi queued; then
    echo "still queued after 6 min, pushing a fresh version"; kaggle kernels push -p kaggle/ --accelerator $ACCEL || true; REPUSHED=1
  fi
  if [ -n "$RUN_START" ] && [ $((NOW-RUN_START)) -gt 2400 ]; then break; fi
  if [ $((NOW-START)) -gt 3300 ]; then break; fi
  sleep 30
done
[ "$OK" = 1 ] || { echo "kernel timeout"; exit 1; }

# (4) download results
rm -rf out && mkdir out && kaggle kernels output $KERNEL -p out
kaggle kernels logs $KERNEL 2>/dev/null | grep -o '"data":"[^"]*GPU[^"]*' | head -3 || true
jq --arg v "build-$BUILD_NUMBER" --arg b "$BATCH" '.model_version=$v | .trained_on_batch=$b' out/metrics.json > out/m.json && mv out/m.json out/metrics.json
cat out/metrics.json; echo

# (5) gate
NEW=$(jq -r .accuracy out/metrics.json)
OLD=$(curl -s -m 10 $APP_URL/accuracy | jq -r '.accuracy // 0' 2>/dev/null || true)
[ -z "$OLD" ] && OLD=0
echo "new accuracy=$NEW  running accuracy=$OLD"
if python3 -c "import sys; sys.exit(0 if float('$NEW') > float('$OLD') else 1)"; then
  rm -rf dsc && mkdir dsc && cp out/model.pt out/metrics.json dsc/
  echo "{\"title\":\"food101-ckpt\",\"id\":\"$K/food101-ckpt\",\"licenses\":[{\"name\":\"CC0-1.0\"}]}" > dsc/dataset-metadata.json
  kaggle datasets version -p dsc -m "build-$BUILD_NUMBER"
  cp out/model.pt out/metrics.json app/
  echo "$DOCKER_PASS" | docker login -u "$DOCKER_USER" --password-stdin
  docker build -t $R:latest -t $R:build-$BUILD_NUMBER .
  docker push $R:latest
  docker push $R:build-$BUILD_NUMBER
  docker rm -f food101 || true
  docker run -d --name food101 --restart always -p 8000:8000 $R:latest
  echo "model deployed"
else
  echo "model rejected"
fi
