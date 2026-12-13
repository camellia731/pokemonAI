# Champions Live

Pokémon Championsの日本語シングルバトルをブラウザで読み取り、Poke-Zeroの選出・技・交代候補を表示するWindows向けローカルWebアプリです。対戦ルールはM-Cです。

## ShowdownでAIと対戦する

プロジェクト直下の **Launch Showdown.cmd** を起動し、`Ready` が出たらブラウザで `http://127.0.0.1:8000/` を開きます。英数字のゲスト名を選び、チーム編集から `[Gen 9 Champions] BSS Reg M-C` の6体を登録してください。「ユーザー検索」で `PokeZero Local` を選び、同じ形式で対戦を申し込みます。AIの既定チームは `pokezero/champions/local/team.txt` です。

`gen2_v3` を対戦相手にするときは、プロジェクト直下の PowerShell で次のコマンドを実行し、`PokeZero Gen2 V3` に挑戦します。サーバーの起動も同時に行う場合は `--connect` を外します。AI側の6体も指定する場合は、Showdown形式のテキストファイルを `--team` で渡せます。

```powershell
& '.\Launch Showdown.cmd' --connect --name 'PokeZero Gen2 V3' --checkpoint 'pokezero/champions/local/gen2_v3/ema_best.pt'
```

Showdownサーバーと公式クライアントは `Ninjask/third_party/` の `pokemon-showdown` と `pokemon-showdown-client` に置き、それぞれ `node build` で構築します。クライアントの確認済みリビジョンは `24c266052dbe037322c8b84a2d99b0085839e3bd` です。Pythonは実機版の依存関係に加え、`websocket-client` を使います。対戦サーバーは `127.0.0.1` で待ち受けます。ブラウザは公式の画像などをインターネットから読み込みます。起動ウィンドウで `Ctrl+C` を押すと停止します。 [公式クライアントの構築手順](https://github.com/smogon/pokemon-showdown-client/blob/master/README.md)

## 起動

プロジェクト直下の **Launch Champions.cmd** をダブルクリックします。既定で **pokezero/champions/local/gen2_v5/ema_best.pt** を読み込みます。ChromeまたはEdgeで **http://127.0.0.1:8765/** を開きます。停止するときは起動用のウィンドウを閉じます。

### USBでミラーリングする

1. AndroidでUSBデバッグを有効にして、データ通信対応のケーブルでPCに接続します。
2. 映像パネルの「Android 画面共有」で「Tango を開く」を押し、タブレットを接続して **Screen Mirror** を開きます。最初の接続ではブラウザとタブレットの両方で許可を求められます。
3. Champions Live に戻り、「入力設定」でゲームバージョンを入力します。「画面共有を開始」を押し、Chrome または Edge の共有ダイアログで Tango のタブを選びます。Windows のキャスト等で映している場合は、共有先にミラーリングのウィンドウを選べます。
4. 「映像を受信中」と表示されたら、右パネルの「対戦状況」と「対戦ログ」で読み取った状態と行動を確認できます。対戦ログは新しいターンから並び、技・交代・ひんし・HPの変化を表示します。「AIが使うパーティ」の「管理」では Showdown 形式の6体を登録でき、「切り替え」で保存した編成を選べます。共有は上部バーの「停止」で終了します。

交代画面では、使用できる控えを確認でき次第表示します。場の情報が揃うとAIが順位を出します。映像断の記録がある場合も、確認できた交代先と盤面で推論し、未確認の情報があることを表示します。

「管理」では保存済みのShowdownテキストを編集し、不要なパーティを削除できます。ターン進行中の切り替えや使用中の編成の編集は次の対戦から反映されます。従来の登録済み編成も一覧に表示されます。

映像処理とPoke-ZeroはPC内のローカルサーバーで動作します。日本語OCRはWindows標準機能を既定で使います。TangoのWebページは最初にインターネットから読み込みます。WindowsのキャストにはタブレットとPCのMiracast対応が必要です。USB接続で他のADBアプリが端末を使用中の場合は、Tangoでの接続前にその接続を終了します。 [Tangoの接続手順](https://help.tangoapp.dev/index.html) [TangoのUSB接続の説明](https://tangoadb.dev/tango/daemon/usb/) [Windowsのキャスト手順](https://support.microsoft.com/en-gb/windows/hardware/display-graphics/screen-mirroring-and-projecting-to-your-pc-or-wireless-display)

### 録画で画面を校正する

1. 映像パネルの「録画ファイル」を選び、同じタブレットの M-C 録画を指定して「録画を再生」を押します。対応形式は MP4、MKV、MOV、WebM です。
2. 目的の場面で一時停止し、「画面を校正」からフレームを固定します。ミラーリングの余白や操作パネルが映る場合は、最初に「ゲーム領域」を選んでゲーム画面を囲みます。共有先ごとに配置が変わる場合は校正プロファイルを分けます。
3. 選出、技選択、交代、強制交代、進行中、対戦ログ、結果画面ごとに固定 UI の基準枠を登録できます。認識しにくい場合は「対戦準備中」「マッチアップ」「レート・順位」にも基準枠を登録してください。ターン進行中は文字内容が変わらないメッセージ欄の枠などを使います。
4. 同じ画面の各読み取り範囲を登録します。相手の選出6枠は「アイコンで照合」を選択して、アイコン1体の中心と全体が入る範囲を指定します。図鑑アイコンを読み込んだ場合、6枠を図鑑に照合します。使用可能か判別する欄は、同じ位置の有効・無効の見本を両方保存します。相手HPは色が充填されるバー全体を囲みます。
5. 校正後に選出の前から再生します。「認識を訂正」では過去の観測時刻・項目を選んで訂正できます。試合中の対戦ログを読み直した場合も、状況に応じて欠けた観測を補えます。

対戦ログ、録画コピー、チームと画面プロファイルは **pokezero/champions/local/** に保存します。観測、訂正、推論時間は試合ごとのJSONLに残ります。実機画像からの初回校正と精度計測は端末ごとに行います。

### 棋譜を出力する

「対戦記録」で試合を選ぶと、「棋譜 TXT」と「棋譜 JSON」を保存できます。JSON は AI への入力に使えます。結果画面の検出時または映像を停止したときに、`local/records/<試合ID>/` に `battle-log.txt` と `battle-log.json` を自動保存します。試合後のレートを読み取れた場合は棋譜を更新します。ZIP にも両方の棋譜と元の観測、根拠画像を収録します。

棋譜には勝敗、自分の選出、相手の見せ合いと観測できた出場、ターンごとの技・交代・HP・ひんしなどを記録します。時刻は映像内の経過時間です。HP や出場は画面で確認できた時点に記録します。ゲージ推定の HP、映像断、判読できなかった行動、未確認の勝敗は棋譜に表示します。元の観測ログに保存済みの訂正は、棋譜にも反映されます。

同じ字幕の複数フレームから技名と使用者を読み、技の仕様とその時点の盤面から対象を決めます。ライブ表示、AI用の盤面、棋譜はこの判定を共有します。「要確認」では元の読み取りと根拠画像を確認できます。技名と使用者を別々のフレームで読んだ場合は両方の画像を保存します。自分の技の候補に対応するPPが次のターンに減っていれば、確認欄にその差分も表示します。AIが未確認の履歴を含む盤面で提案した場合は順位欄に表示します。

試合後は「対戦記録」の「相手の構築」に見せ合いの6体、出場順、判明した技・持ち物・特性、メガシンカとひんしを表示します。相手のレートも読み取れた場合は一緒に保存します。出場を3体確認するまでは、残りの出場状況は未確認として記録します。

「対戦準備中」の番号で自分の選出順を確定します。VS 画面から両者のレート、試合後の画面から自分のレート・順位・獲得 VP を読み取ります。レート増減は対戦前後の値が揃った場合に計算します。強制交代画面で相手 HUD が隠れる場合は、演出中に数字とゲージが一致して確認できた同じ相手の HP を引き継ぎます。

勝敗の文字認識が安定しない場合は、結果画面の基準枠と「左側に LOSE が表示」「右側に LOSE が表示」の有効・無効の見本を登録すると、画像のパターンも照合します。

JSON には選択画面時点の盤面と読み取れた操作の残り秒数を収録します。判明した相手の技・特性・持ち物、技の使用回数から推定した相手の残り PP、行動順から分かる素早さの範囲は TXT と JSON の両方に記録します。場の残りターンは標準の継続時間に基づく推定です。

## 再構築

Python 3.13、OpenCV、PyAV、NumPy、PyTorchと、このワークスペースのNinjaskを使用します。NinjaskのWindows用wheelはRustのWindowsツールチェーンを指定してmaturinで構築します。

    python -m pokezero.champions --no-browser --checkpoint pokezero/champions/local/gen2_v5/ema_best.pt

既定のデータフォルダーに学習時の形式JSONと、IDと埋め込みのNPZを配置します。モデルファイルは `--checkpoint` で指定します。日本語辞書を再生成する場合は次を実行します。

    python -m pokezero.champions.prepare_names pokezero/champions/local/gen9championsbssregmc.json pokezero/champions/local/names-ja.json

端末固有の日本語表記は **aliases-ja.json** に追加できます。キーは species、move、ability、item で、各値にShowdown IDから日本語名の配列への対応を記入します。

相手の図鑑照合には **pokezero/champions/local/champions-sprites/sprites/** のPNGを起動時に読み込みます。再構築時は素材リポジトリを **pokezero/champions/local/champions-sprites/** に取得してください。確認済みのリビジョンは **4953be0b8f2eee5415255c4e0bb2bdec6065c75b** です。 [図鑑アイコンの素材リポジトリ](https://github.com/KevinToodlepoot/pokemon-champions-sprites)

通常色素材と形式JSONを配置したら、色違いのチャンピオンズ用アイコンを **pokezero/champions/local/shiny-icons/** に取得できます。選出画面と対戦中のアイコン照合で、通常色と同じ種族IDを使います。 [PokéAPIのアイコン資料](https://github.com/PokeAPI/sprites#champions)

    python -m pokezero.champions.prepare_shiny_icons
