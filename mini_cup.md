# 小大会で構築を学ぶ

構築AIは大会の候補と参加者の公開6匹を受け取り、全参加者に使う構築を1つ決める。大会中は練習結果に応じて次に試す案を選び直せる。大会が変わると練習結果はリセットする。過去の大会で学習した重みは残る。本番リーグへの書き込みは行わない。

## 保存済みモデルから1構築を作る

プロジェクト直下で PowerShell を使う。初回は CPU で実行した。出力には新しいファイル名を使う。

```powershell
$python = uv python find 3.13
$env:PYTHONUTF8 = "1"
$env:OMP_NUM_THREADS = "2"
$env:RAYON_NUM_THREADS = "2"
$cup = "artifacts/mini_cup/v1"
& $python -m pokezero.cup_draft $cup artifacts/mini_cup/example.json --seed 711 --trials 4
```

[構築コマンド](pokezero/cup_draft.py) は最初に8匹から選べる28組を比較し、第一候補の2匹についてそれぞれ技1枠に別の合法技を2つ加えて比較する。元の28案も残す。標準出力と JSON の `packed` が最終案。`trace` の `best` はその時点での第一候補、`tried` は次に試した案、`results` は各相手への両席平均で、勝ちを+1、負けを−1とする。

- `--trials 0` が既定。4なら異なる4案を試す。1案の費用は相手数の2倍。標準の練習相手は旧リーグ003の20構築。`--field` で1行1構築の packed ファイルに変更できる。
- `--baseline` は既存の見せ合いValueの上位から試し、練習首位を出す。現時点で有力な比較対象。技を変更する元の構築もこの方式で決めるため、両方式で全く同じ候補を使う比較には下記の大会評価を使う。
- `--proposals 9` なら従来の凍結Drafterで6匹を生成してから選ぶ。`--parent team.txt --slots 2 5 --proposals 9` なら指定した親の2、5枠目だけを作り直す。
- 保存例は[8匹からの構築](artifacts/mini_cup/v1/rental.json)、[Value方式](artifacts/mini_cup/v1/baseline.json)、[従来の生成器を使った構築](artifacts/mini_cup/v1/draft.json)。いずれも動作例で、実戦で強さを確認した構築とはいえない。

## 学習の仕組み

[大会生成](pokezero/mini_cup.py) では既存の完成型を種族ごとにまとめ、種族、型、相手を抽選する。ルール上の合法性は各候補で検査する。3種目を順に出す。

| 種目 | 選択肢 |
| --- | --- |
| rental | 8匹から6匹。学習時は28案から無作為に9案、評価時は全28案 |
| moves | 2匹の技をそれぞれ元の技を含めた3択で変更。全9案 |
| mix | 6匹を丸ごと別々に組んだ9案 |

[構築モデル](pokezero/cup_builder.py) は凍結対戦AIの Transformer が出す味方6匹の表現と見せ合いValueを使う。相手は公開情報だけを入力し、対戦中の選出や行動は両者のAIが決める。新たに学習する29,377パラメータは事前の見積もりと、ある案の予測誤差を別案へどれだけ反映するかを決める。練習結果を用いたリッジ回帰を通して勾配を流す。練習数を0〜4案の間で変え、別シードでの全候補の得点予測を訓練する。手順や種族に個別のボーナスはない。

評価時の自動練習では、現在の予測が一番高い未試行案を試し、結果を反映して繰り返す。最後は全案から選ぶ。試す順序の規則は固定で、直接学んでいるのは得点予測とその更新方法。未試行案の情報価値や最終順位を直接最適化する目的関数はまだない。

## 初回の結果

[設定と候補](artifacts/mini_cup/v1/plan.json) を固定し、学習192大会と評価60大会に分けた。自分と相手の両方で、学習用204種と評価用50種のベース種族は重複しない。既存の対戦AIの事前学習に含まれた可能性はある。各大会に相手は2構築、練習と採点で同じ相手を使い、乱数を分けた。採点は各大会4戦、計240戦。対戦は先読みなしの凍結モデルで、本番の6世界Searchでの順位や未対戦の相手への勝率は測っていない。

| 比較 | 実戦で試す案数 | 評価得点率 |
| --- | ---: | ---: |
| 一様抽選の期待値 | 0 | 53.0% |
| 既存Valueの首位 | 0 | 61.7% |
| 構築AIの初手 | 0 | 58.8% |
| 無作為4案の練習首位 | 4 | 61.3% |
| 同じ無作為4案の結果を構築AIに渡す | 4 | 61.7% |
| 構築AIが順に試し、最後も決める | 4 | 65.4% |
| 既存Value上位4案の練習首位 | 4 | **72.5%** |

[固定した練習案の結果](artifacts/mini_cup/v1/report.json) と [順番も決める場合の結果](artifacts/mini_cup/v1/active.json)。最初の収集は14,624戦。後者では評価60大会の未測定の練習結果を2,720戦で補完した。比較時に各方式が参照する練習結果は4案分だけ。両方式とも同じ候補、相手、乱数で比較した。

構築AIとValue上位4案の差は−7.1ポイント。大会単位で上回ったのは5、下回ったのは11、同点44。大会ごとの得点差の標準誤差は3.3ポイント。事後に構築AIが試した4案から練習首位を出し直すと66.7%だった。練習前後で第一候補が変わった大会は26。次の改善では最初の4案に有力な案を含められるかを重視する。

## 別の保存先で学習する

```powershell
$new = "artifacts/mini_cup/replay"
& $python -m pokezero.mini_cup $new --workers 4
& $python -m pokezero.cup_builder $new
& $python -m pokezero.cup_builder $new --active
& $python -m pokezero.cup_player "$new/plan.json" "$new/player" --workers 2 --pairs-per-task 2
& $python -m pokezero.cup_player "$new/plan.json" "$new/player" --evaluate
```

最後の[対戦AIの学習](pokezero/cup_player.py)は独立して実行できる。訓練大会の各種目から2対面ずつ両席で選び、6世界Searchを蒸留する。初回は[12戦、341局面](artifacts/mini_cup/v1/player/metrics.json)で[新しい対戦モデル](artifacts/mini_cup/v1/player/candidate.pt)を保存した。評価用の60大会でシャッフル後の先頭案を2相手に当て、担当構築と席を入れ替えた。[先読みなしの新旧対戦](artifacts/mini_cup/v1/player/audit.json) は新モデルが235勝245敗。更新を採用する根拠は得られなかった。

[構築モデル](artifacts/mini_cup/v1/builder.pt)は学習時と同じ対戦モデルを要求する。別の対戦モデルに切り替える場合は `player.pt`、`fmt.json`、`target.npz` をそろえた別のフォルダを `--inputs` に渡し、新しい保存先で大会収集から行う。従来の生成器も使う場合は `drafter.pt` を加える。
