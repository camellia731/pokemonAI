# pokemonAI

**初めて読む人・引き継ぐAIへ**　[第8世代までの結果](HANDOFF.md#第8世代までの結果) に勝率と構築・選出の変化を、[設計判断の引き継ぎ](HANDOFF.md#何を試しなぜ方針を変えたか) に試した構造や採用を見送った理由をまとめた。

自己対戦の本筋は [6世界Searchを混ぜた自己対戦と対戦AIの蒸留](mixed_selfplay.md) を参照。別の小規模実験で [価値モデル1個による4匹登録・2匹選出と型の改良](experiments/value_cup/README.md) を試した。リーグの運用は [direct_cycle.py](pokezero/direct_cycle.py) が入口。[使い方と予算](experiments/cycle_live/direct.md) には、1匹を指定した構築生成と、保存済みの003から別の保存先で始める手順がある。

| 目的 | 読み始める場所 |
| --- | --- |
| 構築AIと対戦AIを世代ごとに更新し、個別の効果を調べる | [実行と結果](mixed_selfplay.md) ・ [棋譜収集](pokezero/selfplay_search.py) ・ [蒸留](pokezero/selfplay_distill.py) ・ [組み替え評価](pokezero/selfplay_eval.py) |
| 自己対戦で2匹・3匹・6匹の構築をまとめて学習する | [学習結果と使い方](selfplay_cup.md) ・ [大会と更新](pokezero/selfplay_cup.py) ・ [Modal実行](experiments/cycle_live/selfplay.py) |
| 3匹・6匹を丸ごと生成し、6匹から3匹を選ぶ通常ルールで元のモデルと対戦する | [生成例と成績](team_cup.md) ・ [生成](pokezero/duo_draft.py) ・ [6世界Searchで比較](pokezero/cup_match.py) |
| 1匹を指定して相棒と型を生成する。2対2シングルでDrafter本体を学習する | [使い方と成績](duo_cup.md) ・ [相棒生成](pokezero/duo_draft.py) ・ [学習](pokezero/duo_cup.py) |
| 小大会で構築AIを学習し、練習結果を使って6匹を決める | [使い方と初回結果](mini_cup.md) ・ [構築](pokezero/cup_draft.py) ・ [学習](pokezero/cup_builder.py) |
| ローカル対戦 | [Launch Champions.cmd](Launch%20Champions.cmd) ・ [Launch Showdown.cmd](Launch%20Showdown.cmd) |
| Drafterで構築を作る | [direct_draft.py](pokezero/direct_draft.py) ・ [teambuilder.py](pokezero/teambuilder.py) |
| 候補を絞り、昇格を判定する | [direct_selection.py](pokezero/direct_selection.py) ・ [cycle_decision.py](pokezero/cycle_decision.py) |
| 見せ合いと対戦を実行する | [cycle_matches.py](pokezero/cycle_matches.py) ・ [search.py](pokezero/search.py) ・ [belief_filter.py](pokezero/belief_filter.py) |
| 対戦AIを蒸留し、構築AIを模倣学習する | [direct_player.py](pokezero/direct_player.py) ・ [direct_learning.py](pokezero/direct_learning.py) |
| 保存・検証と実行 | [cycle_store.py](pokezero/cycle_store.py) ・ [cycle_checks.py](pokezero/cycle_checks.py) ・ [cycle_runner.py](pokezero/cycle_runner.py) |
| 対戦中の別の手をオフラインで比較する | [pilot_study.py](pokezero/pilot_study.py) |
| 先発の特性と後続の技を一緒に探し、成功した手順を分解する | [条件探索の実験と再現手順](experiments/condition_search/README.md) |
| 相互作用を学習したDrafterの提案を6世界Searchで試す | [新しい後続24種での評価](experiments/condition_search/learning.md) |
| 自由対戦から後の一手を有効にした過去の判断を探し、別の型で再試行する | [逆向き探索の実験と再現手順](experiments/hindsight/README.md) |
| 型、選出、一手のどの変更が効いたかを切り分ける | [20対面と対策選出の検証](experiments/attribution/README.md) |
| 全60選出の成績差から見せ合いの方策を学ぶ | [選出の学習実験](experiments/preview_learn/README.md) |
| 双方の選出を探索し、子の型を親に移す | [実験と再現手順](experiments/pilot_study/team_search.md) ・ [team_search.py](pokezero/team_search.py) ・ [lineup_search.py](pokezero/lineup_search.py) |

## 内部の処理を変更するとき

| 入口 | 担当する処理 |
| --- | --- |
| [search.py](pokezero/search.py) | 単発とバッチの探索を統括する。2手先と3手先で、同じ公開情報を持つ局面のまとめ方と評価処理を共有する。 |
| [search_belief.py](pokezero/search_belief.py) ・ [belief_filter.py](pokezero/belief_filter.py) | 前者が型候補と見せ合いの情報を扱い、後者が対戦中の観測に応じて相手の仮説を更新する。 |
| [search_preview.py](pokezero/search_preview.py) ・ [search_network.py](pokezero/search_network.py) | 前者が選出候補と3対3の模擬戦、後者が自分と仮想の相手の行動確率を扱う。 |
| [search_leaves.py](pokezero/search_leaves.py) ・ [search_payoff.py](pokezero/search_payoff.py) | 先読み後の局面を評価し、相手の応手を含む利得表から方策を求める。 |
| [teambuilder.py](pokezero/teambuilder.py) | `redraft_slots_batch` で親の1〜6枠を生成し、模倣学習で更新する。種族・技・配分の候補は [draft_catalog.py](pokezero/draft_catalog.py)、生成記録の学習用変換は [draft_replay.py](pokezero/draft_replay.py) にある。 |
| [search_distill.py](pokezero/search_distill.py) | 蒸留用の対戦を収集する。局面の保存・読込は [distill_buffer.py](pokezero/distill_buffer.py)、重みの更新は [distill_fit.py](pokezero/distill_fit.py) が担当する。 |

旧スクリプトの `draft_team`、`draft_teams_batch`、`redraft_slots`、`complete_partial_teams_batch` は廃止した。用途別の呼び出し例は [complete_team](pokezero/direct_draft.py) と [生成テスト](scripts/test_direct_draft.py) を参照。見せ合いの単発実行には `search_1ply_decision(is_preview=True, ...)`、利得表の計算には `solve_payoff_matrix_full` を使う。

単体蒸留CLIは既存のチェックポイントから開始する。別構造の学生モデルを初期化する `--fresh-student` と `--student-*`、Raw対戦を追加する `--base-games` 系、旧2軍や固定型バンクを注入する機能は廃止した。単体CLIではモデルの重複読み込みを省いたため、同じシードでも旧版と再学習後の重みが異なる場合がある。現行リーグは [scheduled_player.py](pokezero/scheduled_player.py) 経由で学習する。

## 状態を確認する

このPCのプロジェクト直下で PowerShell から実行する。以下のコマンドは対戦や学習を開始せず、現役の版も変更しない。

```powershell
$python = uv python find 3.13
$env:PYTHONUTF8 = "1"
& $python -m pokezero.direct_cycle --store artifacts/phase4/league_cycle status
& $python -m pokezero.direct_cycle --store artifacts/phase4/direct_comparison verify --name paired003
```

旧リーグの003は参照専用。比較用の `paired003` は保存した試合と当時の判定を検証するために残している。新しいリーグは別の保存先で初期化する。

## 回帰テスト

上の PowerShell 設定で、次のコマンドからアプリ側のテストを実行できる。ローカルのモデル・対戦データ・Ninjask が必要。エンジン本体のテストは別管理。

```powershell
$env:OMP_NUM_THREADS = "2"
$env:RAYON_NUM_THREADS = "2"
& $python -m pytest -q -p no:cacheprovider pokezero scripts experiments review
& $python -m scripts.test_leaf_batch_parity
& $python artifacts/maintenance/check_search_parity.py
```

最後のコマンドは、固定したCPU環境で[内部整理前の探索結果](artifacts/maintenance/search_parity_before.json)と現在の結果を比較する。処理時間は比較しない。比較元を保存し直すときだけ `--baseline` を使う。

## 旧版とデータ

- [ファイル内部の整理直前のソース](artifacts/maintenance/before_internal_cleanup.zip) に、分割前の探索、構築生成、蒸留の実装とテストがある。
- 旧PSRO、旧リーグ、`expert_iter`、過去の実験・ノートブックなどの[退避対象一覧](artifacts/maintenance/retired_sources.txt)。古い報告書にあるコマンドやリンクの一部は当時のソースに対応する。
- [整理前のソース](artifacts/maintenance/before_code_simplification.zip) はモデルや対戦データを含まない。以前の実装を確認する場合は、下の例のように別の空の場所に展開する。
- `artifacts/`、`experiments/`、`replay_pools/` には現在の入力もある。特に `cycle03/inputs/target.npz` は埋め込み、`cycle_live/inputs/validation.json.gz` は自動評価用の候補元と過去の除外対象。新しいリーグの履歴も評価パネル生成時に照合する。

```powershell
Expand-Archive -LiteralPath artifacts/maintenance/before_code_simplification.zip -DestinationPath ../pokemonAI-old-source
```
## GitHub版の準備

学習済み重み、ローカルの対戦記録、大容量のデータは含まない。Ninjask は以下の手順で作業時のソースを復元できる。ビルド方法は Ninjask の README を参照。

```powershell
git clone https://github.com/dcabatin/Ninjask.git
git -C Ninjask checkout e6bb6babd57b92a5d5aec187ee32971ab0e0e0fa
git -C Ninjask apply ../ninjask.patch
```
