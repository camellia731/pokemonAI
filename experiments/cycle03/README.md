# Cycle 03 実行仕様

Cycle 02最終1軍48構築・本番の `drafter.pt`・対戦AI `player/gen_02/distilled.pt` から始める。構築の採点中は対戦AIを固定する。1ラウンドの規模は次の通り。

| 工程 | 設定 |
| --- | --- |
| 候補生成 | 親の1〜2枠を再生成する通常候補3,584件。未開拓の合法種族を1枠に指定する候補256件。別の親から実際の型を移植する交叉256件。計4,096件 |
| Raw | 候補あたり8戦。勝率順115件と落選組からの無作為13件を通過させる |
| 軽量Search | 128件 × 16戦、2世界、計2,048戦。上位30件と無作為2件を決勝へ送る |
| 決勝Search | 32件 × 32戦、6世界、計1,024戦。変更枠の実選出と実戦成績で昇格を判定する |
| 2軍 | Searchを経験した候補から32セルの代表を保管する。現役1軍のすべての構築に対して2種族以上の差を要求する。地域・メガ形態などは種族重複ルールと同じ単位で数える |

未開拓種族は現役1軍と2軍で登場回数が最少の合法種族から順番をシャッフルして引く。指定種族の型と味方は既存の構築AIで補完する。新しい2系統も通常候補と同じ試合・選抜を受ける。1軍の入れ替え後は既存の2軍代表にも種族条件を適用する。`psro_history.jsonl` で生成・軽量Search・決勝・昇格・2軍保管の件数を生成元別に追える。

Cycle 02最終2軍32件に種族条件だけを当てると、2種差を満たすのは2件で、3種差を満たすのは0件だった。種族差はチームの構成を測る指標で、戦術の違いは従来どおり実戦の軌跡で区分する。8戦から16戦にすると五分の勝負の勝率推定の標準誤差は17.7から12.5ポイントに下がる。同じ計算予算で試せる候補は半分になるので、実際の選抜効果は決勝の勝率順枠と無作為枠で観測する。

### 本番と保存先

専用の起動スイッチは `--cycle03`。Cycle 02を再現するときは `--cycle02` を使う。デプロイ時、新しいModalワークスペースの専用入力ボリューム `pokemonai-cycle03-inputs-v1` に、ローカルのCycle 02資産4件（Gen 2プレイヤー・構築AI・最終1軍・評価用の旧2軍）を1件ずつ保存する。ローカルと転送先のSHA-256を検証し、再デプロイ時は既存ファイルを照合して足りないものだけを転送する。計算ジョブはこの入力を読み取り専用で開く。新しいラウンドと学習済みモデルは新ワークスペースの `main` 環境にある `pokemonai-cycle03-production-v1` に保存する。ローカル回収先は `experiments/cycle03/results`。起動後はPCを切っても実行が続き、次回は保存済みラウンドから再開できる。

新アカウントを専用名で認証し、まず `whoami` でそのワークスペース名を確認する。各操作ではこの名前とプロファイルの組を照合する。

```powershell
uvx --from modal modal token new --profile cycle03-alt --no-activate
uv run --no-project --with modal python experiments/cycle03/manage.py whoami --profile cycle03-alt
```

以下の `$cycle03Workspace` を `whoami` が示した新アカウント名に置き換えて実行する。

```powershell
$cycle03Workspace = '<新アカウントのワークスペース名>'
uv run --no-project --with modal python experiments/cycle03/manage.py deploy --profile cycle03-alt --workspace $cycle03Workspace
uv run --no-project --with modal python experiments/cycle03/manage.py start --profile cycle03-alt --workspace $cycle03Workspace --rounds 10
uv run --no-project --with modal python experiments/cycle03/manage.py status --profile cycle03-alt --workspace $cycle03Workspace
uv run --no-project --with modal python experiments/cycle03/manage.py download --profile cycle03-alt --workspace $cycle03Workspace
```

`--rounds 1` は1ラウンド完了で終了する。10ラウンドと有効な2軍がそろえば、2軍20%混合で対戦AIを2世代学習する。評価はCycle 02・Cycle 03各最終1軍を共通の対戦カードに使い、新旧対戦AIをRaw・6世界Searchで各64ペア（先後交代128戦）、計512戦で比べる。各条件で席交代をペアとして95%区間を計算する。
