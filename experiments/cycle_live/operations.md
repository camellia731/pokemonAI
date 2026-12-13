# 旧単一リーグの運用記録

> 旧コマンドは退避済み。現在の操作は [direct.md](direct.md) を参照。

2026年12月12日の[交代処理の修正](../../review/turn_recovery.md)以降、新しい試行は `singles-pending-move-v1` を記録する。旧試行は保存済みの結果で検証できる。旧版の対戦を含む試行に修正版で試合を追記することはできない。新しい試行で最初に利得表を更新する際、旧版のカードは再利用しない。20構築を各6戦で評価する場合は全1,140戦を見込む。Modal の cycle_live はこのフォルダの `inputs` にある修正版を使用する。以前の Cycle 03 用の同名ファイルは旧版。

[本番コマンド](../../pokezero/live_cycle.py) は1回で1世代を扱う。新しい管理先の [active.json](../../artifacts/phase4/league_cycle/active.json) が1つの版を指し、その版の `league.json` と `player.pt` を一緒に使う。リーグは `history` に順番付きのpacked構築、`p` に同じ順番の混合重みを持つ。別プロセスからは `pokezero.cycle_store.current(root)` で同じ版のID、モデルのパス、リーグを一度に読める。起動済みクライアントには自動配信しない。

## 保存結果の確認

プロジェクト直下のPowerShellで実行する。以下の確認はGPUジョブを起動しない。

```powershell
$python = (uv python find 3.13)
$env:PYTHONUTF8 = "1"
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
$env:OPENBLAS_NUM_THREADS = "1"
$env:RAYON_NUM_THREADS = "3"
$root = "artifacts/phase4/league_cycle"
$inputs = "experiments/cycle_live/inputs"
$fmt = "artifacts/gen9championsbssregmd.json"
$emb = "experiments/cycle03/inputs/target.npz"
& $python -m pokezero.live_cycle --store $root status
& $python -m pokezero.live_cycle --store $root verify --name 001
& $python -m experiments.cycle_live.audit
```

`verify` は保存済みの対戦と学習結果を照合し、相手と席の対応、試合数、判定、候補モデルのハッシュ、混合重みを再検証する。初回用の `audit` は符号反転の全列挙、対戦相手別勝数、選出、入れ替えた席も確認する。

## 実行例（002で使用した入力）

次のコマンドは有料のModal A10を使う。環境とアカウントは既存のCycle 03用チェックを使う。元モデルがあるボリュームは読み取り専用。出力はローカルのラウンド別フォルダに回収する。ローカル実行ではModalの設定は不要で、`--backend cuda` または `--backend cpu` と適切なワーカー数を指定する。

```powershell
$env:MODAL_PROFILE = "cycle03-new"
$env:MODAL_ENVIRONMENT = "main"
$env:PYTHONPATH = (Get-Location).Path
$env:CYCLE03_MODAL_WORKSPACE = (uv run --no-project --with modal==1.7.0 --python 3.13 python -c "from experiments.cycle03.account import verify;import os;print(verify(os.environ['MODAL_PROFILE']))")
& $python -m pokezero.live_cycle --store $root start --name 002 --backend modal --workers 6 --budget "$inputs/next/budget.json" --panel "$inputs/next/panel.json" --format-json $fmt --embeddings $emb --bank "$root/runs/001/prepared/plan.json" --payoff-cache "$root/runs/001/payoffs.json"
```

上は実行手順の例で、002の名前・予算・評価パネルは使用済み。003は [別の入力](inputs/003) を使った。両回とも実際には `--publish` を付けて、検証に合格した変更だけを自動反映する設定にした。002で構築もモデルも変わらなかったため、003も001の利得表を引き継いだ。新規の回では未使用の名前・シード・評価パネルと、現行リーグに対応する利得表を指定する。手動で採否を確認する場合は `--publish` を省き、検証後に `apply` を実行する。

```powershell
& $python -m pokezero.live_cycle --store $root verify --name 002
& $python -m pokezero.live_cycle --store $root apply --name 002
```

* `--bank` は過去の候補JSONの `pool` または1行1構築のpackedファイルを受け付ける。各完成型を現役の1枠に入れ、他の5匹を保持する。合法性と重複を確認し、親番号と変更枠を `origins.json` に保存する。省略すると現役からだけ組み換える。今回は更新済みの現役だけで56候補、上記の履歴を加えると3,321候補を確認した。未登録の型を新しく考案する部分は別工程。
* `--source` は初回用のリーグと重み、または用意済みの候補プールを渡すために使う。新しい管理先の初期化では `--source experiments/dual_proposal/results/plan.json --player artifacts/phase4/cycle02/player/gen_02/distilled.pt` を指定する。初回条件は [予算](inputs/budget.json)・[評価相手](inputs/panel.json)・[旧カード](inputs/payoffs.json)。初回と同じ条件の再実行には空の管理先を使う。
* 同じ管理先で評価用の6種組やラウンドシードを再利用すると新規開始を拒否する。評価用の型と候補・現役の型も照合する。作成コマンドは `python -m experiments.cycle_live.panel --seed <未使用のシード> --out <新しい出力先>`。組み替え元の型は固定なので、合成パネルを何度も使うと型への適応が起こり得る。長期の外部評価には別の未使用データが必要。
* 各工程の対戦回数は予算JSONで指定する。初回構成で20相手なら、予選240戦、共通選抜は最大320戦、独立確認96戦、蒸留用160戦、対戦AI試験160戦。両方合格なら新しい対戦AIで構築をさらに96戦確認し、ここで不合格ならプレイヤーだけを更新する。リーグとプレイヤーを両方維持する場合は利得表の更新は不要。プレイヤーが変わる場合、または以前の利得表がない場合は、更新後の全190カードで1,140戦。1構築だけの更新で有効な旧カードがあれば114戦を追加する。
* ラウンド内で選抜と独立試験のシードを分離する。構築とプレイヤーの判定は個別に片側5%を使い、多数の世代を通した誤昇格の確率までは制御しない。毎回の1位に対して同じ試験を繰り返す運用は避ける。

## 中断と巻き戻し

途中で止まったら同じ名前で `resume` を使う。完了済みの工程を再利用し、通信断の場合は保存した呼び出しIDで結果の回収を試みる。リモートでの確定失敗や結果期限切れを検出した場合は該当IDを退避する。次の `resume` では該当工程が再実行され、料金が発生し得る。学習工程の途中経過はエポック単位では保存しない。

```powershell
& $python -m pokezero.live_cycle --store $root resume --name 002 --backend modal --workers 6
```

切り替えは全判定が完了してから行う。途中で他の処理が先に版を更新した場合は、古い結果による上書きを拒否する。巻き戻しには現在の版IDが必要。以下を実行すると直前のリーグとモデルに戻るため、復旧時だけ使う。

```powershell
$current = (& $python -m pokezero.live_cycle --store $root status | ConvertFrom-Json)
& $python -m pokezero.live_cycle --store $root rollback --expected $current.id
```

巻き戻し後は復元内容に新しい版IDを発行する。初回実行の記録は [runs/001](../../artifacts/phase4/league_cycle/runs/001) に残る。旧Cycle 02・03の出力は復旧操作でも変更しない。
