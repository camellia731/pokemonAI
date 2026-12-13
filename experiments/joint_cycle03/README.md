# 6匹の構築から勝敗までをつなぐ追加学習

Cycle 02から分岐した独立実験です。学習入口・評価器・入力・回収した結果はこのディレクトリ内にまとまっています。通常のプロジェクト起動時は元の `pokezero` が読み込まれます。実験用のコマンドだけがこのディレクトリを先に参照します。

## 保存先と停止・片付け

| 用途 | 場所 |
| --- | --- |
| 実験アプリ | `pokemonai-joint-cycle03` |
| 実験専用Modalボリューム | `pokemonai-joint-cycle03-v1` |
| 過去モデル | `pokemonai-phase4-production-v1` を読み取り専用でマウント |
| ローカルの実験一式 | `experiments/joint_cycle03/` |
| ローカルに回収した旧構築AI | `artifacts/phase4/cycle02/psro/drafter.pt` |

Cycle 02を使うときは従来の入口と `artifacts/phase4/cycle02/player/gen_02/distilled.pt` を指定します。新世代を本番に採用する設定変更はありません。

途中で止めたい場合は、実験専用のアプリを停止します。結果を残したい場合は、削除前に専用ボリュームのファイルを取得してください。

```powershell
uvx --from modal modal app stop pokemonai-joint-cycle03
```

実験を丸ごと片付ける場合は、停止後に次のコマンドで専用ボリュームを削除し、ローカルの `experiments/joint_cycle03` を削除します。ボリューム削除は元に戻せません。以前のボリュームと上表の旧構築AIはCycle 02の資産です。

```powershell
uvx --from modal modal volume delete pokemonai-joint-cycle03-v1
```

## 実行条件

- Cycle 02本番の構築AIとGen 2プレイヤーを開始点とし、世代ごとに250構築を自由生成。自作同士500戦・自作対過去500戦、両席とも見せ合いと戦闘で6-world Searchを使用。各生成構築は先後3戦ずつ経験します。構築側は生成したチームの終局結果を受け取り、プレイヤーは同じ試合からSearchの判断を学習します。ターン上限中断は構築側の学習から除外します。
- 過去の練習用104構築、直接対戦で参照するCycle 02最終1軍48構築、共通相手パネル33構築は、正規化した構築キーで相互に重複を除きました。分割は今回の追加学習についてのもので、過去モデルの学習履歴には既知の構築が含まれ得ます。詳細は `inputs/pools.json` にあります。
- 学習後に固定した構築AIが対戦相手を見る前に256構築を生成。合法な重複はそのまま保持します。比較相手はCycle 02の最終1軍から一様抽選し、モデルとチームを一緒に席交換します。直接対戦512戦と、同じカードで新旧の構築・操縦者を組み替えた4条件各512戦を実施。共通のパネル操縦者は凍結したCycle 01 Gen 2です。

## ログと回収

リポジトリ直下から実行します。状態確認と結果回収はGPUを起動しません。

```powershell
uvx --from modal modal app logs pokemonai-joint-cycle03 -f
uv run --no-project --with modal python experiments/joint_cycle03/results.py status
uv run --no-project --with modal python experiments/joint_cycle03/results.py download
```

実験の呼び出しIDは `call_id.txt` にあります。学習済みモデルは `results/training/gen_02/`、対戦結果は `results/evaluation/summary.json`、個別のカードは `results/evaluation/parts/` です。
