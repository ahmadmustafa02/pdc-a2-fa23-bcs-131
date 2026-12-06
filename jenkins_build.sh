# ===== Jenkins Freestyle -> Execute shell =====
# Bindings needed: KAGGLE_API_TOKEN (secret text), DOCKER_USER + DOCKER_PASS (username/password)
set -e
K=ahmadmustafabutt
R=ahmadmustafabutt/fa23-bcs-131-food101
APP_URL=http://localhost:8000
ACCEL=NvidiaTeslaT4        # confirm the T4 x2 value with: kaggle kernels push --help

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

# (2) start retraining on Kaggle (T4 x2)
kaggle kernels push -p kaggle/ --accelerator $ACCEL
sleep 60

# (3) poll, 40 minute timeout
OK=0
for i in $(seq 1 80); do
  S=$(kaggle kernels status $K/food101-train || true); echo "kernel: $S"
  if echo "$S" | grep -qi complete; then OK=1; break; fi
  if echo "$S" | grep -qiE "error|cancel|fail"; then echo "kernel failed"; exit 1; fi
  sleep 30
done
[ "$OK" = 1 ] || { echo "kernel timeout"; exit 1; }

# (4) download results
rm -rf out && mkdir out && kaggle kernels output $K/food101-train -p out
jq --arg v "build-$BUILD_NUMBER" --arg b "$BATCH" '.model_version=$v | .trained_on_batch=$b' out/metrics.json > out/m.json && mv out/m.json out/metrics.json
cat out/metrics.json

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
