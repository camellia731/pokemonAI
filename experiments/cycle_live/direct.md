# Drafterを直接使う単一リーグ

[実験結果](direct_report.md) ／ [本体](../../pokezero/direct_cycle.py) ／ [標準予算](direct_budget.json) ／ [全体の案内](../../README.md)

## 実装

1. [生成](../../pokezero/direct_draft.py) は、現役ごとに1枠の変更を32件ずつ作る。同種の型変更と種族の自由変更を交互に使う。別に、試行の少ない20種を選び、各種について同じ親と残す3匹を固定し、指定した1匹の型と続く2匹を32件ずつ作る。種族の試行回数はリーグへの反映時に進める。選出回数は別集計。319フォルムを254種単位で巡回し、同種のフォルムは順に試す。合法性・重複で再生成し、再試行の上限では件数が減る場合がある。メタモンの1技は直接生成用のカタログで扱う。
2. [選抜](../../pokezero/direct_selection.py) では、各相手について指定種ごとの最高予測を求める。20相手に対し、改良側は異なる20構築、探索側は異なる20起点を、見せ合いValueの合計が最大になるよう割り当てる。単一モデルの推論とSciPyの割当ソルバーを利用。固定型バンクや種族別の手書き加点は使わない。
3. 予選は1候補につき指名相手に3シード両席。探索側の3匹が見せ合いの候補に含まれなければ、最後の1候補だけを差し替える。最終的にどれを選ぶかはSearchに任せる。予選成績は発見の診断と模倣教師に使用。40件すべてを通常の共通選抜に送り、同じ3組の相手・シード、両席で順位を決める。同点順は事前固定。現役と同じ公開6種なら該当枠を優先し、親も一致すれば親を対象とする。新しい6種なら混合重み最小の枠。独立した24組両席で1候補と現役を各48戦比較する。子が五分以上で正の差、片側符号反転検定 p ≤ 0.05、引き分けと未完了がない場合に合格。
4. [対戦AI](../../pokezero/direct_player.py) は現役対候補の160戦を使用。探索側の練習にも末尾差し替えを許し、同じ公開6種同士を避ける。同じモデルの直近3世代分がそろった時点から、ローリングで蒸留する。対戦AIの試験は40対面×4シード×両席の320戦。自動生成する[評価パネル](direct_panel.py)は以前に使った検証用の個体を再利用するが、公開6種組の再利用と練習側の完全同型は除く。未知環境の評価には別途、新規の外部データが必要。
5. [構築AI](../../pokezero/direct_learning.py) は予選と共通選抜を合算してチームが勝ち越し、変更個体の選出時にも勝ち越した枠だけを模倣する。指定種の選択そのものに損失を掛けない。未完了のある候補を除く。確認や昇格試験の結果は教師に入れない。学習候補を別保存し、同じモデルによる3世代分がそろえば新旧で同条件の候補を生成する。通常選出で両方式の2系統を各20相手×3シード両席、最大480戦で比較し、一致した提案の重複試合は共有。相手ごとに差をまとめて判定する。モデルごとの検定は個別の片側5%。世代をまたぐ多重比較の誤りは制御していない。

構築と対戦AIの両方が合格した場合は新しい対戦AIでもう一度構築を確認。構築交代だけなら既存の利得表を再利用し最大19カードを更新する。対戦AIを替えた場合は190カードを再計算する。構築やモデルの採用がない世代でも、反映すると探索回数と練習履歴は進む。

## 1匹を指定して相棒を作る

プロジェクト直下のPowerShellから実行。出力は新規ファイルのみ。CPUで実行できる。[試した8案](pelipper.json) は合法生成の例で、勝率は未評価。雨を降らせるペリッパーとメガリザードンYを組ませた案もある。指定種との連携を実際に学んだかは別に検証が必要。

```powershell
$python = (uv python find 3.13)
$env:PYTHONUTF8 = "1"
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
$env:OPENBLAS_NUM_THREADS = "1"
$env:RAYON_NUM_THREADS = "3"
$old = "artifacts/phase4/league_cycle"
$fmt = "artifacts/gen9championsbssregmd.json"
$emb = "experiments/cycle03/inputs/target.npz"
$draft = "artifacts/phase4/cycle02/psro/drafter.pt"
& $python -m pokezero.direct_draft --store $old --format-json $fmt --embeddings $emb --drafter $draft --parent 0 --slots 0 1 2 --anchor pelipper --proposals 8 --seed 74526 --out artifacts/phase4/pelipper-example.json
```

番号は0始まり。`--slots 0 --keep-species` でその1匹の型を再設計し、`--slots 0` で自由に補充する。これらの例では `--anchor` を省く。起点を指定する場合は、残す味方と種族が重複しない枠を選ぶ。

## 検証と次世代

```powershell
& $python -m pokezero.direct_cycle --store artifacts/phase4/direct_comparison verify --name paired003
& $python -m experiments.cycle_live.compare_direct
```

上の確認は保存済みの試合を使用する。比較専用の `paired003` には旧判定を残している。実運用では別の保存先で、現在の003から開始する。以下は新規開始の例。事前準備はローカルで完結する。実用時の候補生成ではローカルの既存Python環境に加えてSciPyが必要。

```powershell
$root = "artifacts/phase4/direct_league"
$budget = Get-Content experiments/cycle_live/direct_budget.json -Raw | ConvertFrom-Json
$budget.seed = 74525
$budget | ConvertTo-Json | Set-Content artifacts/phase4/direct-next.json -Encoding utf8
& $python -m pokezero.direct_cycle --store $root prepare --name first --source "$old/runs/003/next.json" --player "$old/runs/003/inputs/player.pt" --payoff-cache "$old/runs/003/payoffs.json" --drafter $draft --budget artifacts/phase4/direct-next.json --format-json $fmt --embeddings $emb --auto-panel
```

## Modalで実行する場合

このPCの既存プロファイルを使う場合は次の設定でアカウントを照合する。

```powershell
$env:MODAL_PROFILE = "cycle03-new"
$env:MODAL_ENVIRONMENT = "main"
$env:PYTHONPATH = (Get-Location).Path
$env:CYCLE03_MODAL_WORKSPACE = (uv run --no-project --with modal==1.7.0 --python 3.13 python -c "from experiments.cycle03.account import verify;import os;print(verify(os.environ['MODAL_PROFILE']))")
```

次の `resume` は有料GPUジョブを開始する。`--until screen` で予選まで、`--until confirm` で確認まで実行できる。省略で練習・更新候補の保存と必要な試験まで完了する。成功済みの工程は再利用する。交代処理を修正する前の利得表は再利用しないため、20構築・各6戦で全1,140戦の再計算が発生しうる。

```powershell
& $python -m pokezero.direct_cycle --store $root resume --name first --backend modal --workers 6
& $python -m pokezero.direct_cycle --store $root verify --name first
```

検証後の反映は `apply --name first`、版の確認は `status`、復旧は `rollback --expected <現在の版ID>`。いずれも上の `--store $root` に続ける。次回は新しい名前と未使用のシードで `prepare` し、初回用の `--source`、`--player`、`--payoff-cache`、`--drafter` を省く。`--auto-panel` の代わりに `--panel` で検証用のpacked構築配列を指定できる。初回の反映前の比較用記録は学習履歴に含めない。
