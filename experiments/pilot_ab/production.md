# 単一リーグで次の候補を用意する

2026年12月12日に [league_round.py](../../pokezero/league_round.py) から初期リーグ20構築と3,321候補を処理した。出力は [results/league](results/league) に隔離した。既存の Cycle 03 コマンド、稼働中のプレイヤー、保存済みのリーグを更新する処理は呼んでいない。

## 今回確認した範囲

|工程|確認内容|
|---|---|
|公開情報での採点|[preview_grid.py](../../pokezero/preview_grid.py) で前回の159,408カードをCPUで再計算。保存済みGPU予測との最大絶対誤差は約0.00000143。V1、V2、Sの推薦は84件すべて一致した。|
|予選結果の取り込み|[proposal_pool.py](../../pokezero/proposal_pool.py) に前回の予選結果を入力し、28相手の判定を全件再現。重複を除くと17構築。|
|リーグ内の推薦|現リーグ20構築をそれぞれ指名相手にした。V1が11種類、V2が12種類で、合わせて20構築。V1の最多推薦は6回。評価用の40構築と前回の指名相手28構築は入力から除外した。|
|対戦表|[予選表](results/league/screen.json) は20相手×2候補×3シード×両席の240戦。[練習日程](results/league/practice.json) は20組×4シード×両席の160戦。この2ファイルは準備済みで対戦は未実施。|
|蒸留|[scheduled_player.py](../../pokezero/scheduled_player.py) から席交換2戦、1エポック、重みの再読み込みをCPUで確認。同じ収集・学習関数を使ったGPUでの別の448戦は [本実験](README.md) に記録した。|

## 新しいラウンドの作成

プロジェクト直下で実行する。今回の入力例は [前回の計画](../dual_proposal/results/plan.json) を再利用する。新しいデータで必要なのは候補の packed 文字列配列 `pool`、現リーグの配列 `history`、同じ順序で合計1の重み `p`。入力に `hashes` があればモデル、ルール、埋め込みとの一致も検査する。入力の外部相手、勝敗、過去の選抜結果は読み込んで選抜に使わない。候補作成と重み推定はこのコマンドの上流にある。

```powershell
$python = (uv python find 3.13)
$env:PYTHONUTF8 = "1"
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
$env:OPENBLAS_NUM_THREADS = "1"
$r = "experiments/pilot_ab/rehearsal"
$player = "artifacts/phase4/cycle02/player/gen_02/distilled.pt"
$format = "artifacts/gen9championsbssregmd.json"
$tables = "experiments/cycle03/inputs/target.npz"
& $python -m pokezero.league_round --source experiments/dual_proposal/results/plan.json --out $r --player $player --format-json $format --embeddings $tables --device cpu --seed 74522 --pairs 3 --repeats 4
```

新規出力先を指定する。同じ実験を再現する場合の例で、シードや予算を強さの条件には使わない。新しいラウンドではシードを更新する。`--pairs` は各相手で試す席交換ペア数、`--repeats` は練習の反復数。`--alternative S` は練習用の2案目だけを切り替える。外部相手に由来する勝率や種族別の補正は使わない。

## 予選と練習を分けて扱う

1. **予選**ではV1とV2を同じ相手、同じシード、両席で実測する。勝数が同じならV1を残す。既存の [Modal実行器](../scenario_search/cloud.py) はCycle 02固定の入力を読み取り専用で使用し、モデル等のハッシュが異なると停止する。別の教師を使う場合は実行器にも同じ教師を供給する必要がある。
2. **練習**では同じ相手への推薦2案を互いに対戦させる。指名相手そのものを練習に加えない。ラウンド内で繰り返し推薦された候補は練習に繰り返し登場する。収集は両者6世界Search、個体の変更と相手の実績カタログは無効。決着せずターン上限に達した場合はSearchの価値推定を残す。
3. **候補の扱い**は相手別の予選通過を `shortlist`、同一候補をまとめた一覧を `unique_shortlist` として出力する。どちらも構築番号で、対応するpacked文字列は同じファイルの `pool` にある。Sを練習に選んでも予選表は変わらない。SとV2が同じ候補ならV2として試合に出る。

以下の最初のコマンドは課金対象のGPUを起動する。アカウント設定は[前回の手順](../dual_proposal/README.md)を参照。2番目のコマンドは保存された予選結果を同じ計画と照合する。最後のコマンドはローカルのGPUで練習を実行する。CPUなら `--device cpu` に変更する。

```powershell
uv run --no-project --with modal==1.7.0 --python 3.13 python -u -m experiments.scenario_search.cloud "$r/screen.json"
& $python -m pokezero.proposal_pool --plan "$r/plan.json" --predictions "$r/predictions.npy" --screen "$r/screen.json" --scores "$r/screen.scores.json" --repeats 4 --seed 74522 --out "$r/shortlist.json"
& $python -m pokezero.scheduled_player --manifest "$r/practice.json" --player $player --format-json $format --embeddings $tables --workers 1 --device cuda --seed 74522 --out "$r/student"
```

## 本番更新の前に残る判断

指名相手ごとに選んだ構築が、そのまま対戦相手を知らずに登録する6匹として強いとは限らない。まず予選通過候補の中から共通のリーグ混合で評価する1案と比較対象を固定し、[独立した昇格試験](../scenario_search/README.md) に進める。

**構築を作った親とリーグで実際に交代する相手を区別する。** [親の照合結果](results/lineage.json)では、全3,321件で元の親と変更した1枠が一致した。親の供給源は671構築。このうち現リーグの20構築を親に持つ子は76件、予選推薦20件中では6件だけだった。残り14件では、生成元の親に勝っても現リーグのどの席を改善したかは分からない。

生成の診断には元の親との比較を使える。本番では入れ替えたい席を選抜時点で指定し、独立試験では挑戦者とその席の現役を同じリーグ混合・乱数・両席で比較する。試験終了後の比較対象変更や次点の繰り上げを避ける。この手順なら、リーグ外の親から生まれた構築も競争できる。どの席の入れ替えがリーグ全体の対応力を改善するかは未検証であり、この自動更新は今回の実装範囲に含めていない。

プレイヤーの差し替えはこの判定から切り離す。構築を固定し、候補プレイヤーと現行プレイヤーの担当を同じ対戦で交代させて検証する。構築とプレイヤーを同時に変えると改善の原因が分からなくなる。今回の入口は `candidate.pt` と `metrics.json` までを作り、リーグへの昇格や現行重みの切り替えを自動実行しない。
