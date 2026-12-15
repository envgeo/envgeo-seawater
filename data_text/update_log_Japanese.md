# 更新履歴

## 1.3.6.dev0（未リリース、v1.3.5後）

- Excelのシート選択を追加。最初は１枚目を読み込み、空または読み込み失敗の場合は以前のアップロードを解除します。
- Quick Visualizerはアップロードデータの確認に絞り、同梱データとの比較は各可視化ページで行います。描画候補の行数上限を超えた場合はアップロード行を抽出し、フィルター後CSVは全行を保持します。
- Salinity–δ¹⁸Oでアップロード点の回帰参加を選択可能にしました（初期設定オン）。Mappingでは凡例の表示と位置を選べます。Vertical Sectionのアップロード補間は初期設定オンのままです。
- データセット選択とCSVでEnvGeo Dataset、Around Japan、アップロードデータを区別します。

### 最近の変更と代表条件での確認

- Depth Profileで推定プロファイルをオフにすると、線につながらない点の表示が自動でオンになります。その後は変更でき、設定JSONでは保存した両方の設定を復元します。軸範囲が不正な場合は警告を表示し、地図とダウンロードを利用できます。設定JSONには不正な軸の初期範囲を保存します。
- Depth Profileの初回描画中にデータを切り替えると、表示設定が意図せず変わる問題を修正しました。
- Depth Profileでは、条件に合う設定JSONを自動復元します。復元フィルターを解除すると、選択中のJSONも解除されます。保存したCSVを再アップロードして出所と線のまとまりを再利用でき、繰り返し保存しても管理列が増えません。同梱データ側のCSV列も維持します。
- Depth Profileでは、不正な設定を受け付けず、保存時の入力データや選択データセットを利用できない場合は自動復元を止めます。復元欄にデータの選択状態、不一致時やアップロード解除の手順を表示し、JSONを適用できず以前のフィルターが残る場合も明確にします。
- アップロード時、認識した数値列で読み取れない値に品質フラグを付け、元の値を記録します。小文字の `year`・`day` も認識します。同梱データの重複候補を非表示にしても、再アップロードした行は残します。
- Vertical Sectionの測線選択地図には有効な座標を持つ行を表示し、座標が欠けた行はアップロードデータに残します。

- 静的なMatplotlib図を個別に作成し、ページ処理を順番に実行して、同時利用時の図や保存画像の混線を防ぐようにしました。代表的な同時利用とPNG出力を確認しました。同時利用時は他の静的図ページの処理完了を待つ場合があります。
- Integrated Visualizerが共有のデータ読み込み関数を差し替える処理を削除しました。Correlation Overviewにはアップロードデータを結合せず、独自のアップロード対応があるワークフローは従来どおり利用できます。架空データを使う同時セッションのテストで共有関数が差し替わらないことを確認しました。

- Depth Profileで、描画機能を持たないキャンバスでも図の下の凡例の余白を計算できるようにしました。凡例を下に配置した画面と保存PNGを確認しました。
- Vertical Sectionの海底地形設定で初期値の重複指定による警告を解消しました。GEBCO・250 mの初期値と、海底表示を切り替えた後の地形・塗りつぶし範囲の保持を確認しました。

- 読み取れない空欄以外のアップロード座標に品質フラグを付け、元の入力を品質情報に保持します。月・日が有効な整数の範囲外の場合もフラグを付けます。共通フィルターで不正な月のため除外された行は、出所・品質情報を確認しCSVで保存できます。空欄の座標は従来どおり欠損として扱います。

- CSV形式の案内とセミコロン区切りの可能性への警告を追加しました。区切り文字や小数点形式は自動変換しません。アップロード欄にはDateからYear・Month・Dayを自動補完しないことを明記しました。有効な年がない場合は共通フィルターに案内を表示し、静的図の５ページではタイトルを`Y:Unknown`とします。代表的な架空データで実画面を確認しました。

- Mappingのコンター補間から無限大などの非有限値を除外し、CSVの描画判定を揃えました。概要統計は元のフィルター後データ行を残しつつ有限値だけで計算します。架空データを使い、画面とダウンロードした統計レポートを照合しました。
- データのアップロードとフィルタリングをサイドバーに置き、図・地図・測線などページ固有の設定をメイン画面に整理しました。日英マニュアルを更新し、設定場所の役割も説明しました。
- インタラクティブ図でアップロード独自の数値列の選択・色分けを改善し、色分け値が欠損した同梱・アップロード点を別々に表示切替できるようにしました。固定色の点は色分け値の欠損だけでは除外せず、描画・除外件数とCSVの状態を分かりやすくしました。
- 地図上で地点を選択してCSVに保存する **Extract sampling data from map** を追加しました。連動地図の凡例、欠損点、表示範囲、日付変更線の扱いを改善しました。アップロードデータへの地域フィルターは、他のフィルターを適用したままオフにできます。
- Depth Profileのグループ判定と表示を改善し、距離設定と設定JSONの保存・内容確認・復元に対応しました。CSVにはグループ情報と描画状態を含めます。推定プロファイルや繰り返し観測の解釈には注意が必要です。
- Vertical Sectionで日付変更線をまたぐ測線や折れ線の途中頂点の保持に対応し、補間対象、海底地形の欠損、外挿、出力の案内を整理しました。beta表記は外しましたが、科学的な制約は文書に残しています。
- Quick Visualizerの設定、候補件数、品質情報を整理し、カラーマップ反転を追加しました。Data Overlap Checkでは判定基準、比較可能・除外件数、候補の説明、セッション内の暫定判断を整理しました。判断記録は元データや現在の表示には適用されません。
- 対話的HTMLをブラウザの大きさに合わせて表示できるようにし、ファイル名にローカル日時を追加しました。2Dは元の図の縦横比を保ち、3Dはブラウザの表示領域に合わせます。
- 架空データと同梱データを使い、図・地図・CSV・HTMLの代表的な操作と出力を確認しました。利用者による配置やHTMLのサイズ変更・色反転の確認も行いました。全データ・全設定・全端末を網羅する確認ではありません。
- 残課題には、アップロード時の対話的な選択表示とBox変更後の更新、大量データでの性能、重複判断の再開、各ページの設定JSON、他ページのカラーマップ反転があります。

- Interactive 2DplusのCustom 2D/2.5Dでアップロード独自の数値列をX軸・Y軸に選択できるようにし、選択CSVでは元の値を保持します。

- Interactive 2DplusのCustom表示で、選択データの表とCSVにアップロード元の独自列を含めるようにしました。

- Interactive 2DplusのPlot typeを太字にし、Figure controlsを各図の見出しの下に配置して、他ページと同じ淡青色の書式に揃えました。

- Interactive 2Dplusのアップロード列対応に、水深・塩分・水温・δ¹⁸O・δDを任意項目として追加。元の列は保持します。

- 環境診断に日本語フォント依存の説明を追加し、該当パッケージのみが不足しローカルフォントが使える場合はその旨を表示するようにしました。

- 修正: ローカル環境診断でAnaconda環境名による警告をやめ、Pythonのバージョンを確認するようにしました。必須パッケージの一覧も実行時依存関係に合わせました。

- 変更: Vertical Sectionのbeta表記を外し、日付変更線とアップロードデータの扱いを含む現行マニュアルを更新しました。補間などの科学的な注意点は引き続き明記しています。

- Mappingで地域プリセットを変更しても、欠損したアップロード地点の表示設定を維持するよう修正しました。

- Mappingでアップロードデータがある場合、列・マーカー設定がサイドバーにあることを案内するようにしました。

- Salinity–δ¹⁸OとMappingの描画件数・アップロード内訳・品質確認の表示順を揃えました。

- Mappingの描画件数を青字のFiltered plotに統一し、地図表示範囲・座標・表示設定とCSVの描画状態を一致させました。

- Mappingの静的散布図・コンター図に、経度・緯度の目盛り数と文字サイズの設定を追加しました。

- Mappingのアップロード独自列の色範囲の初期値を実データの最小・最大に変更しました（全値が同じ場合を除く）。

- Mappingのアップロード独自列の色範囲について、狭い範囲でも区別できるよう小数桁数と変更幅を自動調整しました。

- Mappingのアップロード独自列の欠損値凡例に、内部名ではなく元の列名を表示するよう修正しました。

- MappingのCSV見出し、フィルター詳細、地図設定ボタンと区切り線をSalinity–δ¹⁸Oの表示に揃えました。

- Mappingの描画件数と除外理由をMap見出しより上のフィルター情報にまとめました。

- Mappingのアップロードデータ品質確認をMapの見出しより上に移動しました。

- Mappingの散布図と採水地点地図でアップロードデータの独自数値列を色分けし、同梱地点を固定色で表示できるようにしました。

- MappingのColors見出しを描画項目とカラーマップの上に配置しました。

- Salinity–δ¹⁸Oの図の設定内の見出しをMappingと同じ太さに揃えました。

- Mappingの静的地図設定内の見出しの文字の太さを統一しました。

- Mappingの描画項目を静的地図設定内に移し、色設定の左に配置しました。

- MappingのMap typeを静的地図設定の最上部へ移し、Map centerと２列に配置しました。

- Mappingのアップロードデータ用設定を、データがアップロードされている場合のみ表示するようにしました。

- MappingのMap centerをColorsと同じ太字・文字サイズの見出しに揃えました。
- MappingのMap centerの表示を他の設定と統一し、地図中心のヘルプを追加しました。
- Mappingの静的地図にタイトル表示のオン・オフを追加しました（初期設定は表示）。
- Mappingの陸域マスク読み込み後にシェープファイルを確実に閉じるよう改善しました。
- Mappingの静的地図設定で経度・緯度とカラーバーの関連項目を２列に整理しました。
- Mappingのカラーバーの長さ・太さを数値入力に変更し、EnvGeoのみと日本周辺の長さの初期値を50にしました。
- Mappingの色範囲を最小値・最大値の数値入力に変更しました。
- Mappingの静的地図設定でMap Centerを最上部に置き、Colormapと色範囲をまとめました。
- Mappingの静的地図設定ボタンを強調し、設定を見出しで整理しました。
- Mappingの静的地図設定とIsotope label styleを、図の上の折りたたみ設定欄に移動しました。
- Salinity–δ¹⁸Oの図の余白を調整し、小さい図ではタイトルと回帰式を折り返して表示します。
- Salinity–δ¹⁸OのFigure controlsの表示設定を２列・２行に整理しました。
- Salinity–δ¹⁸Oで近似式・統計量を回帰直線とは別に表示切り替えできるようにしました。
- Salinity–δ¹⁸OのFigure controlsに図タイトルの表示切り替えを追加しました（初期設定は表示）。
- Salinity–δ¹⁸Oの近似式と統計量を図の下に表示し、データ点との重なりを避けました。
- Salinity–δ¹⁸Oで、アップロードした水深列の名前が異なる場合も水深に対応付けできるようにしました。
- Salinity–δ¹⁸Oのアップロード列の色分け設定名を明確にし、Figure controlsで選ぶ手順を案内します。
- Salinity–δ¹⁸Oの地図で、アップロード独自列のカラーバーが画面外に切れる問題を修正しました。
- 日本語の列名とVSMOWの下付き文字が混在する図タイトルの欠字を修正しました。
- Mapping、T–S、Depth Profile、Vertical Sectionの地図で、条件によってアップロード地点が重複表示される問題を修正しました。
- Salinity–δ¹⁸Oの地図で、アップロード地点が参照地点として重複描画される問題を修正しました。
- Salinity–δ¹⁸Oでデータソースを切り替えた際、塩分とδ¹⁸Oの既定軸範囲が反映されるようにしました。
- Salinity–δ¹⁸OのFigure controlsで、自動反映とスクロールの案内を青字の一文にまとめました。
- Salinity–δ¹⁸Oの図の見出しを描画件数の下、Figure controlsの上に配置しました。
- Salinity–δ¹⁸Oの画面に保存用の図の見出しを追加し、採水地点地図の前の区切り線を削除しました。
- Salinity–δ¹⁸Oの図の同位体カラーバーにVSMOWを右下で表示し、地図では簡潔な表記にしています。
- Custom Parameter Plotのδ¹⁸O・δDの図ラベルにVSMOWを右下で表示します。
- 同位体の図ラベル表記の選択をMapping、T–S、Depth Profile、Custom Parameter Plot、2D・3D/4D、Vertical Sectionなどにも追加しました。
- Salinity–δ¹⁸O図のVSMOWを軸ラベルの右下に表示します。
- Salinity–δ¹⁸Oの図・地図の同位体ラベルを (‰)、/ ‰、×1000から選択できます。値や計算は変わりません。
- 静的な図を作る各ページで、日本語の文字を図と保存画像に表示できるようにしました。
- 共通のカラーマップ選択に「EnvGeo shallow depth」を追加し、対応ページの任意の色分け項目で使用できます。
- Salinity–δ¹⁸Oの抽出データ統計欄にCSVダウンロードの案内を表示します。
- Salinity–δ¹⁸Oで浅層強調の水深カラーマップを独立して選択できます。
- Salinity–δ¹⁸Oの図と地図で使うColormapの選択を追加しました。
- Salinity–δ¹⁸Oでアップロードした任意の数値列を色分けに使用できます。同梱点は単色で残ります。
- Salinity–δ¹⁸Oでアップロードデータの列とマーカーの設定場所をFigure controls直下に赤字で案内します。
- Salinity–δ¹⁸Oの採水地点地図を、図の色分け項目と範囲に連動させました。
- Salinity–δ¹⁸Oの抽出データ表・CSVダウンロード欄に見出しを追加しました。
- 図と地図の設定位置を説明する重複案内を削除しました。
- Salinity–δ¹⁸Oの採水地点地図で、日付変更線をまたぐ地点の初期表示を改善しました。
- Salinity–δ¹⁸Oの図の設定を見出しで整理しました。
- Salinity–δ¹⁸Oの色範囲を最小値・最大値の数値入力で指定できます。
- 色範囲の入力は年・月を整数、水深を小数1桁、その他の項目を小数2桁で表示します。
- Salinity–δ¹⁸Oの色分け設定をマーカー表示設定より上に移動しました。
- Mappingでアップロード地点が除外された場合、座標の欠損・不正と表示項目の欠損を分けて表示します。
- アップロード経度の異なる表記をフィルター・地図用に統一し、変換時は元の値も保持します。
- Salinity–δ¹⁸OのMap controlsに「click to open」の案内を追加しました。

### 塩分軸の目盛り

- Salinity–δ¹⁸Oの塩分軸は、目盛り間隔に応じた小数桁で表示します。
- δ¹⁸O軸も目盛り間隔に応じて小数桁を調整し、正の符号を表示します。



### 近似直線の件数

- Single colorでは、色分け値の欠損に関する設定と説明を非表示にします。
- 色分け値がないアップロード点の表示設定をColor parameterの直下に移し、回帰のNへの影響を説明します。
- フィルター後の回帰に、固定色で表示されるアップロード点を含め、非表示の点を除外します。描画件数とCSVのフラグも一致させました。
- RMSEとR²に、内部的な略称の代わりに回帰対象のデータを表示します。

- 背景とフィルター後の近似直線の対象を明確化し、アップロード行が回帰に含まれる場合は図中に表示します。

- Salinity–δ¹⁸Oの近似直線のNを、実際に回帰計算に使用したデータ数へ修正しました。


### 対話型ページのユーザーデータ

- 2D・3D/4Dでアップロード時に同梱点の表示を保持し、アップロード点の初期値を2Dはサイズ50・枠線1.00、3D/4Dはサイズ10・枠線0.01に変更しました。

- 地図・プロファイル・断面図・静的散布図にも、アップロード表示を同梱データに合わせる切り替えを追加しました。

- 2D・3D/4Dのアップロード点を同梱データと同じ表示へ切り替えられるようにしました。

- 2D・3D/4Dのアップロード点について、形・サイズ・透明度・枠線・色（固定色または共通カラーバー）を設定できるようにしました。
- 2D・3D/4Dページでのセッション内アップロードと共通フィルターに対応し、参照・アップロードデータのCSVを別々に出力できるようにしました。

### 断面図のデータ出力

- フィルター済み参照・アップロードデータを別々に出力し、断面図の描画状況と理由を追加しました。

### Mappingのデータ出力

- フィルター済み参照・アップロードデータの表とCSVを分け、静的地図の描画状況を追加しました。

### 深度プロファイルのデータ出力

- フィルター済み参照・アップロードデータを別々に出力し、プロファイル図の描画状況と除外理由を追加しました。

### T–Sとカスタム図のデータ出力

- フィルター済み参照データとアップロードデータの表・CSVを分け、主図の描画状況と欠損理由を追加しました。

### 塩分–δ¹⁸Oのフィルター済みデータ

- 参照データとアップロードデータを別々にダウンロードし、散布図の描画状況と除外理由を確認できるようにしました。

### 気軽なフィードバック・貢献案内

- 英日Contribution文書を見直し、コード作成、Gitの知識、完成した提案、Pull Requestがなくても、
  短い質問、利用時の気づき、使いやすさの意見、文書改善、ワークフロー案をIssueで共有できることを明記した。
- 不具合確認に役立つ任意の情報と、未公表・利用制限・個人情報など公開できないアップロードデータを
  投稿しないための注意を明確にした。

## v1.3.5（2026-10-17）

以下は安定版v1.3.5に含まれる記録です。CIとwheel buildは通過済みであり、GitHub
Releaseと対応するZenodo archiveは<https://doi.org/10.5281/zenodo.23428743>で公開済みです。

### Custom Parameter Plotの採取地点地図（2026-10-15）

- 開発版専用のIntegrated Visualizer betaを、セッション限定アップロードを保持して
  既存ページのワークフローを試す恒久的な開発ワークスペースとして位置付け直した。
  機能が重なるShared-filter betaは、互換性確認時だけ明示的に有効にする旧機能へ移した。
  アップロードの検証、参照データとの共通フィルター、簡易2D–4D探索は、公開ページ
  User Data Check & Quick Visualizerを通常の入口とする。
- Custom Parameter PlotとUser Data Check & Quick Visualizerの軸候補、プレビュー表、
  利用者向けダウンロードから、内部用の重複監査来歴列を除外した。これらの列は
  可逆的な重複候補表示スクリーンでのみ利用する。
- 開発版専用のIntegrated Visualizer betaにある共通フィルター地図で、マウスホイール
  ズームとPlotlyの操作ツールバーを復旧した。安定版リリースの対象には含めない。
- 開発版専用のIntegrated Visualizer betaにある共通フィルター地図で、有効なアップロード値に
  選択中の色尺度を明示的に適用するよう修正した。Plotly Mapboxの色軸継承に依存して黒く
  描かれることを防ぎ、選択した色項目が本当に欠測の行だけは設定した固定マーカー色で表示する。
- Uploaded dataのみを選んだSampling Location Mapで、同じ行をベースと前景に
  二重描画していた点を修正した。アップロード行が選択中の色分けを共有する場合、
  参照traceがない地図ではアップロード前景traceがカラーバーを表示する。
- Custom Parameter Plotの下部に採取地点地図を追加した。共通フィルター後の参照行と
  セッション内アップロード行のうち、有効な緯度・経度を持つ行を表示する。散布図で選択した
  色分け項目と範囲も利用できる。地点分布を確認する地図であり、補間・元データの変更は行わない。
- 元表に`Dataset`列を含むブラウザアップロードの識別を修正した。共通フィルターと前景描画では
  常に`Uploaded data`として扱い、元の値は`Uploaded source Dataset`として保持する。同梱データと
  誤認してアップロード点が通常の参照系列に混ざることを防ぐ。
- Custom Parameter Plotのアップロード表示と設定保持を改善した。選択したX/Y軸（サイズ指定時は
  サイズ列も）について、アップロード表で有効な値の件数を表示し、測定値の不足と描画不具合を区別
  できるようにした。`Select sub-dataset`適用後も利用可能なX/Y軸・色・サイズの選択は維持し、
  項目が候補からなくなった時だけ安全な既定値に戻す。同じ項目を複数の役割に選んだ場合の表示表も
  安全に扱う。

### 静的地図の投影法選択を保留（2026-10-13）

- 全球表示を繰り返した際にStreamlit Community Cloudが不安定になったため、Mappingページの試験的な静的Cartopy投影法選択を撤回した。確立済みのPlate CarréeによるMappingワークフローは変更していない。Cloudで安全な設計と再現可能な資源検証が整った時点で、投影法選択を改めて検討する。

### ワークフローの位置づけとローカル利用範囲の明確化（2026-10-10）

- 英日README、overview manual、論文原稿で、本ソフトウェアの位置づけを明確にした。EnvGeo-Seawaterは、海水同位体データ、出典情報、引用情報による絞り込み、重複候補監査、図版作成を、EnvGeo・地域・全球・セッション限定のUploaded dataにまたがって扱うことに重点を置き、汎用的な海洋可視化ツールを補完する。
- ローカル利用の範囲を文書化した。導入後は、同梱データの読み込み、フィルタリング、解析、図版生成を、ホストされたEnvGeo-Seawaterサービスに依存せずに実行できる。一方、オンライン背景地図タイルと外部リンクにはネットワーク接続が必要である。

### 重複監査ワークフローの範囲整理（2026-10-07）

- 重複候補ワークフローの収録範囲を確認した。読取り専用のStrong／Review候補抽出、元行の左右確認、監査CSV出力、可逆的な表示スクリーンを提供する。一方、元workbookは変更せず、利用者に各候補の個別判断を要求しない。
- 同梱データ候補の少数目視確認は非公開の作業メモに記録した。これは監査ページの有用性を確認するものであり、確認済み重複manifestや恒常的な除外規則を作成するものではない。
- manualの表現をこの境界に合わせた。恒常的な判断記録や除外はv1.3.5の対象外とし、科学的な利用目的が明確になった時だけ別途検討する。

### 重複監査の改良と利用者向け文書（2026-10-06）

- Streamlitサイドバーで補助機能を区別するため、**[Utils]**としてUser Data Check & Quick VisualizerとData Overlap Checkを分類した。ページ内のタイトルと機能は変更していない。
- 英日併記の**データ重複チェック**マニュアルを追加し、共通の出典フィルターも文書化した。監査ページは元workbookを保持し、観測値を削除しない。
- Strong候補のうち、取り込み後の数値から推定した小数桁の丸め幅に全項目が整合し、同一年月内で一対一対応となる暫定候補を追加した。このCSVは一次資料確認用であり、重複確定または除外リストではない。
- 共通サイドバーに、任意選択・可逆的な重複候補表示スクリーンを追加した。選択した時だけ計算し、既定では全観測を保持する。推奨する一対一・丸め整合候補、または感度確認用の広いStrong候補を非表示にできる。いずれも同梱workbook、元の値、セッション限定のUploaded dataを変更しない。
- 現在の調整可能な暫定既定値を文書化した。Strongは緯度・経度≤0.1°、深度≤5 m、塩分差≤0.1、δ18O差≤0.1‰、Reviewは順に≤0.2°、≤0.2°、≤10 m、≤0.2、≤0.2‰とする。これらは初期スクリーニング基準であり、普遍的な測定誤差閾値ではない。
- 肥大化している共通utility moduleは、公開アプリの挙動を変えない安定化後に責務別へ分割する計画を記録した。

### CoralHydro2k引用補助メタデータの更新（2026-10-06）

- CoralHydro2kの全18,598行について、プロジェクト側の短縮`reference`を完成させた。空欄だった3,258行は、保持されていた`Dataset citation`だけを根拠に、7つの確認済み出典対応から補完した。観測値、完全な出典、来歴列は変更していない。
- 出典を保持した編集版workbookを`71_GLOBAL_Atwood_et_al_2026_v02.xlsx`として版管理し、アプリのasset path、重複確認catalogue、英日来歴文書、現行checksum記録を更新した。v02 workbookは現行の開発、test2、安定版repositoryへ同期済みである。
- 共通サイドバーに、**Area / Transect**の上で使う**Reference / Citation**フィルターを追加した。同梱する海水データはすべて出典referenceを持つ。ブラウザのUploaded dataでreference列がない場合は、表示専用の`No reference recorded`を補い、共通フィルターでも従来どおり利用できるようにした。

### Python 3.13の条件付きサポート明確化（2026-10-10）

- Apple Silicon M1 MacBook AirでのPython 3.13導入失敗を記録した。固定した`numpy==1.26.4`がソースビルドへ移行したが、ネイティブCコンパイラが見つからなかった。この結果はMacStudioでの導入成功記録とは別であり、Cartopyの失敗ではない。
- 英日README、overview manual、移行記録、実行時依存関係コメント、論文原稿を改訂した。CIは引き続きPython 3.10と3.12で実行し、ローカル導入にはPython 3.12を推奨する。Python 3.13はAppleのCommand Line Toolsまたは同等のネイティブビルド環境を前提とする条件付きサポート、Python 3.14は引き続き未対応とする。

### データセット間重複候補の初期確認（2026-10-05）

- 同梱のNASA GISS、PAGES CoralHydro2k、日本周辺統合について、読取り専用の初期スクリーニングを記録した。確認用の閾値ではNASA–Coralに4,068組（より厳しい閾値では2,463組）、日本周辺–NASAには厳しい閾値で139組の候補対があり、日本周辺側131行は主に`Yamamoto et al. (2001)` / `PI=KAWAI`とラベル付けされている。
- 候補対の数は確定した一意の重複観測数ではなく、v1.3.4で元の出典記録を削除しないことを明記した。この初期スクリーニングは、後に公開ページとして実装したStrong／Review基準の監査へ置き換えた。
- 初期プロトタイプでは距離による候補表を試したが、公開監査ページの採用前に、緯度・経度を個別に確認できる差分、有効な年・月一致、深度・塩分・δ18Oの明示的な閾値へ置き換えた。

### 導入文書の更新（2026-10-04）

- HomeのAboutの隣に、英日併記の**Cite**タブを追加した。固定版v1.3.4のソフトウェア
  引用情報と、解析・図表作成・学会発表に使用した各データセットについて原典提供者も引用する指針を掲載した。
- 英日オンラインmanualのnavigationで、同位体・水文マッピングと水温–塩分図をインタラクティブな探索ではなく解析・図版作成へ分類し直した。
- 英日README、overview manual、実行時依存関係コメントを更新し、`python -m pip install envgeo-seawater`を標準導入手順とした。Apple Silicon向けのConda手順は、PyProjまたはCartopyの導入に失敗した場合だけ使うfallbackへ変更した。
- Apple Silicon MacStudioの新規環境で、Python 3.10–3.13に公開済みv1.3.4を導入し、launcher起動まで確認した。Python 3.13では固定したNumPyとPyProjがソースからビルドされるため、導入に数分かかる場合がある。Python 3.14はv1.3.4の固定依存関係では未対応である。
- これは文書と検証記録だけの更新であり、immutableなv1.3.4 tag、PyPI artifact、GitHub Release、Zenodo archiveを置き換えない。

## v1.3.4 — 安定版リリース（2026-10-03）

- review済みstable commit `948b384`をGit tag `v1.3.4`として作成し、GitHub Release
  **EnvGeo-Seawater v1.3.4**を公開した。
- package `envgeo-seawater` 1.3.4を
  [PyPI](https://pypi.org/project/envgeo-seawater/1.3.4/)へ公開した。公開前には
  [TestPyPI](https://test.pypi.org/project/envgeo-seawater/1.3.4/)で確認し、wheelと
  source distributionはいずれも`twine check`を通過した。
- Apple Silicon macOSのcleanなConda Python 3.12環境で、文書化したconda-forgeの
  geospatial prerequisite導入後に本PyPIから再導入した。`pip check`が成功し、
  `envgeo-seawater`が正常に起動することを確認した。
- GitHub ReleaseをZenodoの[record 23117784](https://zenodo.org/records/23117784)として
  archiveした。v1.3.4を利用した成果では固定版 DOI
  <https://doi.org/10.5281/zenodo.23117784>を引用する。全versionを指すconcept DOIは
  <https://doi.org/10.5281/zenodo.23117783>である。

### リリース準備作業の履歴
- `seawater_map`の安定版公開範囲を、Seawaterの10ページとして定義した。開発用の
  Page 90・91とローカル診断用Page 99は、安定版、GitHub Release、Zenodo archiveに含めない。
- 現行の全`dataset/*.xlsx` workbookを、引用付きの学術利用参照コレクションとして維持する。
  来歴、元データの引用、記録済みのアプリ側変換はRelease記録に残し、このpackage判断で
  workbookの観測値は変更していない。
- 地理空間資産のディレクトリ名を`data_beta/`から`bathymetry/`へ変更した。派生GEBCO格子は
  Vertical Sectionで引き続き利用し、開発用の生成スクリプトはwheelに含めない。
- Home本文、英日manual、データ案内、Release確認、コードコメントを更新した。ブラウザuploadは
  セッション限定であり、同梱User Excel workbookはデータ行0件の公開sampleとして維持する。
- 図付きの英日利用ガイドをGitHub Pagesで公開した：<https://envgeo.github.io/seawater_map/>。
  HomeのManual tabと日本語tabから詳細ガイドへ直接移動できるようにし、短いアプリ内ガイドも維持した。

### 準備作業の履歴

- Home内容: 安定版の公開範囲、ブラウザアップロードの利用境界、引用案内、Homeの短い案内と英日ページ別manualの役割分担を明確化した。日本語概要から古いbrowser制約と同時アクセス制約の案内を削除した。

- Release準備: 1.3.4をRelease候補版として設定した。Python 3.10と3.12のCIはともに
  隔離wheelを作成・検証し、Python版ごとにartifactを保存する。予定する安定版は
  `seawater_map`とし、Page 90と91は開発専用として残す。

- 配布文書: 選択した学術利用packageの範囲として、現行の全`dataset/*.xlsx` workbookを
  含める判断を確認した。出典引用、アクセス／来歴記録、記録済みの共通スキーマまたは表示用変換を
  コレクションに付随させ、第三者レコードの所有を主張しない。この判断に伴うworkbookデータの変更はない。

- 整理: 使用しなかったユーザーExcelの試作出力2件とFinder管理ファイルのみを含む
  `outputs/` ディレクトリを削除した。

- 整理: ルート直下の旧オフライン地図スプリント報告（2026-09-23）を削除した。
  現行のoffline／低速ネットワーク時の仕様・制約・検証範囲は
  `docs/offline_operation_log.md` および日本語版を正本として維持する。実装当時の
  記録はGit履歴から参照できる。

- 設計: 配布基盤Sprint 2Dを文書のみの設計レビューとして完了した。監査レポートへ
  Codex確認済み訂正を6件適用した。(1) テスト結果は403 passed、既存pytest
  将来非推奨warning 1件であり、skipは0件。(2) `ENVGEO_OFFLINE`は二つの別問題：
  明示的offline起動（将来機能）とテストのネットワーク分離（別問題、monkeypatchで解決済み。
  `ENVGEO_OFFLINE`はテスト修正ツールではない）。(3) `home.py`の`resolve_path()`は
  `envgeo_assets.asset_path()`に委譲しており、`BASE_DIR`はHomeのMarkdown表示における
  相対画像の補助基準であり、`render_markdown_file()`への引数としてだけでなく英日READMEの
  `render_markdown_streamlit(..., base_dir=BASE_DIR)`直接呼び出しでも使用される。
  並行する資産ローダーではない。
  (4) `--no-binary :all:`はソース配布選択であり、zip-importではない。
  `importlib.resources`移行条件は非ファイルシステムloader・zipapp・組込み配布であり、
  通常のpipインストールではない。(5) `open_asset()`は追加しない。
  (6) `data_beta/make_lightweight_gebco.py`をSprint 3のpackage data allowlist
  監査項目として記録。英日配布計画へSprint 2D設計判断10件を確定記録した：
  標準pip/wheelで実ファイル展開、`asset_path()`維持、`importlib.resources`移行なし、
  Cartopy／GEBCO利用箇所は実`Path`を維持、`BASE_DIR`の役割明確化、
  永続OSキャッシュなし、明示的offline起動保留、GEBCO同梱維持、
  `envgeo-utils`／Earthquake／`src/`移動保留、Sprint 3で依存関係正本・クリーンインストール・
  package data allowlist監査を行う。コード、テスト、設定、dataset、同梱資産は変更していない。

- 実証: `home.py`、`pages/`、同梱資産を移動せず、ローカルSprint 2B〜2C wheel実証を
  完了した。最小限の実験用build metadata、インストール後の`envgeo-seawater`起動コマンド、
  package焦点テスト、英日実証レポートを追加した。Python 3.12 wheelをcheckout外へ導入し、
  公開ページ12件と代表資産の収録、ローカル環境診断ページ・生成物の除外、読取り専用環境での
  Home／Page 34、Streamlit serverの正常起動を確認した。全テストは
  **403 passed、既知のpytest将来非推奨warning 1件**。これはローカル実証であり、依存関係の
  正本、Cloud設定、resource／cache API、公開package方針は変更していない。

- 設計: 配布基盤Sprint 2Aを文書のみの設計ゲートとして完了した。英日計画で、現行の
  `home.py`と同階層`pages/`を維持し、最初のwheel実証では`asset_path()`とGEBCO同梱を
  維持する方針を確定した。`src/`移動、依存関係の正本変更、OS cache／offline実装、
  `envgeo-utils`共通package分離は保留する。Sprint 2B〜2Cで行うローカル・非公開wheel実証の
  範囲と合格条件も明記した。コード、dataset、Cloud設定、同梱資産は変更していない。

- 追加: 外部データworkbookの現行状態メモを英日で追加した
  （`docs/external_dataset_workbook_notes*.md`）。完全な元データ差分とは主張せず、確認可能な
  現行事実のみ（引用、取得日、worksheet／行数、NASA全行の
  `Transect = Nasa_database`がサブデータセット選択専用であること）を記録した。私的な連絡は含めない。
- 更新: 提供されたローカル元データスナップショットと照合して同メモを具体化した。NASAの25,514行は
  共通スキーマの列名対応後に値が等価であり、追加はアプリ側フィールド、`Transect = Nasa_database`、
  手入力QCメモ1件である。PAGESは18,598行と元の50列を保持・対応付け、共通スキーマ列と短縮
  `reference`列を追加している。この列は`Publication citation`から著者名・年を抽出したもので、
  プロジェクト側Python処理が単著では`Surname (year)`、複数著者では`Surname et al. (year)`を作る
  （中間列名は`reference_short`）。長い元引用は`reference_full`として保持する。PAGESでは日付形式のメタデータがExcel日付シリアル値として保存される
  箇所（分析日5,969セル、Station 9セル）も記録した。いずれのworkbookも変更していない。

- 追加: 英日併記のデータセット再配布根拠監査
  （`docs/dataset_redistribution_audit*.md`）を追加した。公開テンプレート・地理資産で
  確認できた規約と、来歴を明確に維持すべき第三者`dataset/`workbookを分離した。全データpackageにも
  保持すべき出典・版・変換・引用のファイル単位記録を示した。またNASA GISSの
  水温メタデータは、T–S Stage 2のTEOS-10変換を一律適用できる根拠にならないことを記録した。
- 修正: 同監査と来歴一覧を、すでに`data_text`に記録されていた取得情報へ正しく接続した。
  NASA GISS v1.22のURL・引用・アクセス日（2026-03-01）は`NASA_references.md`、
  PAGES/NCEIのstudy URL・DOI／引用・アクセス日（2026-03-16）は
  `CoralHydro2_references.md`を参照する。残る不足は取得元・取得日ではなく、再配布規約と
  変換根拠である。
- 確認: 公式規約を確認した。NASA GISSページは自身の研究のためのダウンロードと引用を示すが、
  再配布ライセンスは示さず、出所者の許可による未公表データも一部含む。NCEI規約は連邦作成の
  パブリックドメインデータと、権利を保持し得る非連邦提供データを区別する。Atwood et al.論文の
  CC BY 4.0はNCEIデータセットを自動で許諾するものではない。この根拠に基づく判断境界と次の
  確認事項を英日監査メモへ記録した。プロジェクト方針として、引用を伴う学術利用の配布と来歴記録を
  維持し、公開リリースおよび論文投稿まで提供者への追加問い合わせは行わない。明示的な制限、
  査読者からの指摘、または権利者からの要請が生じた場合にのみ見直す。
- 修正: project workbookにはアプリ側の変更があるため、未変更とは記載しない。判明しているNASAの規約は、
  元データにアプリで利用可能なtransectメタデータがないため、NASA全行に
  `Transect = Nasa_database`を設定することである。これは元データ由来の海洋学的transectではなく、
  アプリ側のグループ化ラベルである。元データ対workbookの簡潔な変更記録は今後の文書化項目とする。

- 整理: 未使用の作業版限定workbook
  `dataset/d18O_upload_data_tmp_seawater.xlsx`を`../過去のパーツ/`へ退避した。
  コード、テスト、文書、公開クローンからの参照は確認されなかった。削除ではなく移動であり、
  他の`dataset/`データは引き続き専用レビューなしに変更しない。

- 修正: 英日地理資産文書を、同梱ファイルとGEBCO公式規約に合わせた。海岸線の実ファイル名・列名、
  約13 MBの派生GEBCO格子、`scipy.io.netcdf_file()`による読込み、GEBCO 2025の完全DOI、
  パブリックドメイン性、帰属、非航法注意を記録した。
- 追加: 英日併記の作業用来歴一覧（`docs/provenance_inventory*.md`）を追加した。再配布の方向性が
  明確な資産と、全データを含むpackageやwheelを主張する前に出典・版・変換・再利用根拠が必要な
  `dataset/`workbookを明確に分けた。

- 追加: 英日併記の簡潔なコード案内（`docs/code_guide.md`、
  `docs/code_guide_Japanese.md`）を追加した。中心モジュール、各ページ、資産ディレクトリ、
  テスト、文書化の役割と安全境界を記載した。`envgeo_assets.py`にも日本語の目的・範囲を追記した。
  長い解説は、各行のコメントを重複させず`docs/`へ置く方針とする。

- 堅牢化: `envgeo_assets.asset_path()` が、実行OS に関係なく Windows 形式の絶対パスを
  拒否するよう修正した。`C:/...`・`C:\\...`（ドライブ＋ルート）および
  `\\\\server\\share\\...`／`//server/share/...`（UNC）は `ValueError('absolute')` を送出する。
  `pathlib.PureWindowsPath.is_absolute()` を `os.path.isabs()` と併用して実装した。
  `C:relative` のようなドライブ相対パスは仕様どおり拒否しない。
- 改善: `test_result_is_under_app_root` の検証を `str.startswith()` から
  `Path.relative_to()` へ変更した（プレフィックス衝突に対し意味的に正確）。
- 追加: `test_rejects_windows_drive_forward_slash`・`test_rejects_windows_drive_backslash`・
  `test_rejects_unc_backslash`・`test_allows_drive_relative_path` の回帰テストを追加した。
  テスト件数：21 → **25 件すべてパス**。

- 追加: `envgeo_assets.py`（配布基盤計画・第1スプリント）を新規作成した。
  `application_root()` はモジュール自身の場所を基準にアプリルートを決定し、
  `asset_path(*parts, required=True)` はそのルートからの相対パスを絶対 `Path` で
  返す。絶対パスと `..` によるルート外参照を拒否し、`required=True` で存在しない
  場合は分かりやすい `FileNotFoundError` を送出する。このスプリントでディレクトリの
  移動やパッケージング設定の追加は行っていない。
- 変更: 以下の直接パス・CWD 相対パスを `envgeo_assets.asset_path()` 経由に移行した。
  `envgeo_utils.py`: `DEFAULT_LOCAL_USER_DATA_PATH`、`dataset/*.xlsx`（5件）、
  `load_coastline_data()` 内の海岸線CSV パス、Page 01 クルーズトラックGIF。
  `home.py`: `resolve_path()` が `asset_path(required=False)` へ委譲するよう変更
  （ホーム動画・テキスト・マニュアル類を網羅）。
  `pages/32`: `_NE50M_LAND_DIR`。`pages/53`: `DEFAULT_GEBCO_PATH`。
  `pages/80`: クルーズトラックGIF。
- 追加: `test/test_envgeo_assets.py`。初期範囲として、ルート検出・CWD 非依存性
  （海岸線CSV・Natural Earth SHP・ユーザーデータサンプル・GIF・GEBCO 不在OK）・
  絶対パス拒否・`..` 参照拒否を検証。上記のクロスプラットフォーム安全性追加後は、
  **25 件すべてパス**（ソースチェックアウト環境）。
- 未実施: `importlib.resources` /パッケージデータ参照、`pyproject.toml`、
  OS ユーザーキャッシュディレクトリ、`coastline/`・`data_beta/`・`dataset/` の
  物理移動。これらは設計記録に従い Sprint 2（リゾルバ検証）・Sprint 3
  （パッケージスケルトン）以降で実施する。
- 確認: クロスプラットフォームのパス安全性修正後、対応環境
  （Python 3.12 / Streamlit 1.63 / Plotly 5.24）で全テストを実行し、
  **397 passed、既知のpytest将来非推奨警告1件**を確認した。警告は
  `test/test_self_contained_html.py`のclass-scoped fixtureに関する既存項目であり、
  資産ローダーの失敗ではない。

- 追加: 英日併記の配布基盤監査・段階的設計記録
  （`docs/distribution_foundation_audit_and_plan*.md`）を追加した。将来の
  `pyproject.toml`／`pip install git+...`に先立ち、資産ローダーと
  ソースチェックアウト互換を整える方針を定めた。アプリ横断の共通コア化は先行しない。
- 確認: GEBCO公式規約を再確認し、GEBCO Gridは帰属・免責条件の下で配布・商用利用を
  含めて許可されるパブリックドメイン資産であることを記録した。
  `docs/geospatial_assets.md`の古い「非商用」表現は、次の文書保守スプリントで訂正する。

- 修正: Git管理するゼロ値の公開サンプル`local_data/user_data.xlsx`について、pandasの将来互換性を改善した。空または全NAのローカルユーザー表は読み込むが、観測値を持たないため参照データとの結合対象から除外する。値を持つローカルユーザー表は従来どおり`User Excel data`として読み込む。
- 追加: 空の指定ユーザーworkbookが、Global参照データ読み込み時にユーザー行を追加せず、pandasの`FutureWarning`も出さないことを確認する回帰テストを追加した。
- 保留: Uploaded dataのオーバーレイ境界ケースで発生しうる、別経路のpandas全NA結合警告は、公開`local_data`サンプルとは無関係な将来互換性の保守項目として切り分ける。

- 変更: `local_data/user_data.xlsx` はGit管理するゼロ値の公開サンプルであることを明確化した。研究者自身のデータはローカル利用のためにこの表へ入力するか、`ENVGEO_LOCAL_USER_DATA_PATH` で別ファイルを指定する。commitまたは公開用同期前にはゼロ値サンプルへ戻す。
- 追加: 引用・ライセンス・リリース準備の英日チェックリストを追加した。

## 1.3.3 - 2026-09-23

### リリース概要

- 低速・通信不能環境での地図表示を強化。Plotly地図は同梱海岸線を重ね、`Coastline (offline)` はタイルを使わないローカル地図として利用できる。
- ページ32の静的Cartopy地図にNatural Earth 50m陸域ポリゴンを同梱し、初回の外部ダウンロードなしで正しい陸域マスクを描画できるようにした。
- ページ03・04・05の主要Plotly図で自己完結HTMLを出力可能にした。保存図にはPlotly.js、ズーム、モードバー、画面サイズ追従を含む。オンライン背景タイルは引き続き外部資産である。
- ブラウザアップロードをセッション限定のまま維持しつつ、常時読み込みのローカル`User Excel data`運用を完成し、Quick Visualizerでデータ出所を明確化した。
- Vertical Sectionは、科学的制約とオフライン入力制約を明記したbetaワークフローとして維持した。
- ページ31・34・37のUploaded data-onlyワークフローを安全化した。単一座標値の
  フィルターでクラッシュせず、無効座標は安全に縮退し、参照データがなくても有効な
  アップロード地点を地図に描画できる。
- 対応環境（Python 3.12 / Streamlit 1.63 / Plotly 5.24）で全テストを確認し、
  **302 passed**。pytestの将来のfixture書式に関する警告1件は記録したが、
  アプリの失敗ではない。

### T-S 密度等値線 Stage 1（2026-09-24）

- 変更: `pages/34_T-S_diagram.py` の内部変数 `sigma_theta` を `sigma0_approx` に
  改名し、σθ ではなく近似的な σ0 を表す名称に統一した。
- 変更: 密度等値線の格子をデータ最小・最大 ±5 ではなく、表示軸範囲
  （`lim_min_X/max_X`、`lim_min_Y/max_Y`）で構築するよう変更した。
  等値線が常に選択された塩分・水温軸の範囲内に収まる。
- 追加: 密度格子にドメインクリップを実装。品質チェック済みの許容範囲
  （塩分 0–50；水温 −5–45 °C）に格子をクリップする。Global 軸設定で負の塩分値を
  選択できても、`gsw.sigma0` には渡さない。
- 追加: Figure controls に **Density contour interval (approx. σ0)** セレクトボックスを
  追加（0.2、0.5、1.0 kg m⁻³；既定値 0.5 kg m⁻³）。従来の `levels=50` （固定本数）を廃止し、
  選択間隔から導出した明示的な等値線値の配列を渡す。範囲が極端に狭い場合や
  有効値が生成できない場合も、例外を発生させず安全に処理する。
- 追加: T-S 図の直下に `st.caption` で近似通知を表示するようにした。
  等値線は実用塩分 ≈ 絶対塩分、現場水温 ≈ 保存温度 で計算した近似的な σ0
  参照格子であり、個々の観測値の密度ではない旨を明示する。
- 変更: README.md および README_Japanese.md の σθ 表記を σ0 近似格子の
  説明に置き換えた。
- 変更: 英日 T-S マニュアルに等値線間隔設定を主な設定欄に追加；近似誤差の
  記述を「データソース・地点・深度・海況により異なる」に修正
  （監査固有の 0.4 kg m⁻³ 数値を削除）。
- 更新: `test/test_ts_density_contour.py` にドメインクリップ、`levels=50` の廃止、
  等値線間隔の選択肢と既定値、明示的レベル生成の検証テストを追加した。
- 保留: Stage 2（TEOS-10 変換ヘルパー）および Stage 3（SA–CT モード）は
  未実装。設計記録は `docs/ts_density_contour_review_and_plan.md` を参照。

### 近似 σ0 参照等値線オーバーレイ — Page 03 パイロット（2026-09-24）

- 手動確認後にパイロット仕様を確定した。既定間隔は**1.0 kg m⁻³**とし
  （0.2、0.5も選択可能）、**Show density contours**で点群を変えずに
  参照線だけを非表示にできる。
- Plotlyでは`contours.coloring="lines"`時に線色が`colorscale`から決まるため、
  `line.color`ではなく固定の半透明グレーcolorscaleを使う。ユーザーの希望により、
  等値線の数値ラベルは控えめなグレーで表示する。
- 近似である旨の注記を、T-S図の直下かつInteractive HTMLダウンロードの前へ移動した。
- Page 34 Stage 1とPage 03パイロット後、対応するPython 3.12環境で全テストを
  確認した：**371 passed、既知のpytest将来非推奨警告1件**。
- 追加: **Show density contours** チェックボックスにより、点群を変えずに近似参照線を
  非表示にできるようにした。等値線とラベルの色・不透明度を下げ、主表示ではなく文脈情報
  として見えるよう調整した。
- 追加: `pages/03_[Interactive]_2Dplus_Visualizer.py` の T–S 散布図に、
  近似 σ0 参照等値線のオーバーレイをパイロットとして追加した。
  Temperature–Salinity 表示にのみ適用し、Salinity-d18O・Custom・dD 表示は
  変更しない。
- 追加: 点密度カーネルを描く `px.density_contour` ではなく、2次元スカラー場の
  等値線を描く `go.Contour` を使用。格子は `gsw.sigma0(S_grid, T_grid)` で計算し、
  散布図の表示軸範囲を基底としてドメイン（塩分 0–50；水温 −5–45 °C）に
  クリップする。負の塩分値は `gsw.sigma0` に渡さない。
- 変更: `go.Contour` トレースを `fig.data` の先頭に挿入（散布点の後ろに配置）。
  塗りつぶしなし、カラーバーなし（`showscale=False`）、ホバー無効
  （`hoverinfo="none"`）、凡例なし。等値線ラベルはグレーで表示。
- 追加: T–S セクションに **Density contour interval (approx. σ0)** セレクトボックスを
  追加（0.2、0.5、1.0 kg m⁻³；既定値 1.0 kg m⁻³）。Plotly の `contours.size`
  パラメータを使用し、指定間隔ごとに1本の等値線を描く。
- 変更: `selected_point_indices` 関数に `scatter_curve_number` 引数
  （既定値 0）を追加。等値線トレースを先頭挿入するとスキャタートレースが
  `curveNumber=1` へずれるため、正しい番号を渡して Box/Lasso 選択を維持した。
- 追加: T–S 図の直下に `st.caption` で近似通知を表示。等値線は近似 σ0
  参照格子であり、個々の観測値の密度ではないことを明示。
- 更新: ページ03 の英日マニュアル
  （`docs/manual/03_2dplus_visualizer.md`、
  `docs/manual_Japanese/03_2dplus_visualizer.md`）:
  主な設定に密度等値線間隔を追加；注意点に近似説明を追加。
- 追加: `test/test_p03_ts_density_contour.py` に静的解析テストを追加。
  `go.Contour` の使用、`px.density_contour` の不使用、ドメインクリップ定数、
  セレクトボックスの選択肢と既定値、`showscale=False`、近似キャプション文言、
  `scatter_curve_number` 引数の存在を検証する。

### 詳細作業記録

- 変更: 従来の固定ローカルブックを、常時読み込み用
  `local_data/user_data.xlsx` へ置き換えた。全行に `User Excel data` という
  データセット名を付け、日本海・日本周辺・全球の各参照データ選択に結合する。
  ブラウザの `Uploaded data` は引き続き別のセッション限定データとする。
- 変更: 旧ローカルブックと同じ「ローカル表の読み込み→Dataset名の付与→
  選択中の参照データへ結合→結合後の共通クリーニング・品質検査」の順序に統一。
- 修正: Excelへのコピー＆ペースト等で数値に通常空白、ノーブレークスペース、
  狭いノーブレークスペース、全角空白が混入した場合、数値変換前に除去するようにした。
  Unicodeマイナスも通常のマイナスへ正規化する。PandasのPython文字列型とPyArrow文字列型の
  両方で動作するよう、正規表現ではなく文字単位の置換を使用する。
- 改善: Salinity-d18O Relationshipで常時読み込み表の行数、フィルターによる除外、
  必須軸の欠損による描画除外を明示。Filtered dataset表はプロット可能行だけでなく、
  Data filteringを通過した全行を表示するようにした。
- 改善: Custom Parameter PlotでX/Yが有効で色分け項目だけが欠損する行を、
  固定色のフォールバックで描画するようにした。
- 確認: 不可視空白付き数値、PyArrow文字列、設定したローカル表の結合、
  ローカル表が存在しない場合の安全な動作に回帰テストを追加。
- 追加: ブラウザアップロード操作の下に、度分秒ではなく10進法で緯度・経度を
  入力することと、入力範囲・10進法の具体例を示す英語注記を追加。Integrated Visualizerにも同じ注記を表示。
- 改善: ブラウザアップロードはセッション限定であり、`User Excel data`は別の常時読み込みローカル表であることを明記。詳しい流れは Home → Show README → User Data Integration へ案内し、アップロード欄の案内文は英語のみに統一。
- 修正: Home内の日本語READMEの相対MarkdownリンクがブラウザURLとして解釈されるため、`localhost` 側の誤ったパスを開く問題を修正。Home内に専用の「日本語版 README」展開表示を追加。
- 修正: `User Data Check & Quick Visualizer` の2D地図でマウスホイールズームが動かず、ページスクロールになる問題を修正。Plotly地図の`scrollZoom`を有効化し、設定を守る回帰テストを追加。
- 改善: Quick Visualizerのサイドバーで、`Uploaded marker style`をData filteringの前へ移動し、他のアップロード対応ページと順序を統一。現在のフィルターでアップロード行が0件になっても、マーカー設定を利用できるようにした。
- 改善: Quick Visualizerでデータがない場合の案内に、サイドバーからCSV/XLSXをアップロードするか、比較データを選ぶことを明記。
- 文書: `CONTRIBUTING.md`を拡充し、不具合報告、機能・新しい応用の提案、継続的なソフトウェア開発への助言・協力を歓迎する方針を追加。共有可能なデータ、科学的な変更、PRの作法も明記。

## 1.3.2 - 2026-09-22

### リリース概要

- 準備: バージョン1.3以降、コードレビュー、実装草案の作成、リファクタリング、テスト、バグ調査、文書整備にAIコーディング支援ツール（OpenAI Codex、Anthropic Claude Code）を本格的に活用する方針を採用。採用したすべての変更は人間の著者がレビュー・編集・検証する。公開向けの方針はREADMEを参照。
- `User Data Check & Quick Visualizer`と、対応する個別ワークフローに共通のブラウザアップロード運用を展開。
- Data filteringで選択した`Uploaded data`を、対応する描画・計算へ統合し、アップロード点は最前面表示を維持。
- Vertical Sectionのアップロード処理とカラーバー操作を改善。補間結果は引き続き科学的検証が必要な実験的ワークフローとして扱う。
- Streamlit 1.63でタブ表示を統一し、旧ローカルユーザーデータブックを将来の削除候補として記録。
- Streamlit 1.63／Plotly 5.24環境で1.3.2の整理後にpytestを実行し、108件合格を確認。

### 詳細作業記録

### 2026-09-22

- 変更: ページ05の名称を`User Data Check & Quick Visualizer`、ソースファイル名を`05_User_Data_Check_Quick_Visualizer.py`へ変更。公開するユーザーデータ入口として役割が固まったため、beta表記を外した。
- 変更: 固定された旧ローカルブックを、設定可能な常時読み込み用表に置き換えた。研究者自身のCSV/XLSX/XLSにブラウザアップロードと同じ前処理を適用し、`User Excel data` というデータセット名を付けて、選択中の各参照データに結合する。ブラウザアップロードは別のセッション限定データとする。
- 変更: ページ05をアップロード単独の`User Data Quick Visualizer`から、`User Data Check & Quick Visualizer`へ拡張。アップロード操作の後に参照＋アップロード共通のData filteringを置き、選択された統合DataFrameをOverview & Quality、任意2D、Salinity-d18O、Temperature-Salinity、任意3D/4D、2D Map、Geographic 3D、フィルタ済みCSV出力へ共通利用する。Integrated Visualizerに分かれていたSummary／Upload preview／Data table／Quality checkを利用者向けの入口へ統合し、ページ90は移行期間中は残す。
- 改善: ページ05に共通海域プリセット、Atlantic／Pacific中心のGeographic 3D、共通カラーパレット、04ページ準拠の深度地図表現、上限付きの詳細hover、混在する測点IDにも対応するArrow安全なプレビューを追加。2D MapとGeographic 3Dは同じ統合フィルタ後DataFrameを使用する。
- 改善: Home、Integrated Visualizer beta、User Data Quick Visualizer、Vertical Section Visualizer内の全タブを、Earthquake Advancedと同じ青系カード型の選択表示へ統一。明暗テーマと狭い画面に対応し、Vertical SectionのColor／Lineタブにも用途アイコンを追加した。
- 変更: 旧3D/4D Visualizer Uploaderを、公開する`User Data Quick Visualizer`として再設計。共有セッションのCSV/XLSXアップロード、列名の自動認識と任意修正、品質確認、任意数値列による2D・3D/4D散布図、経緯度・水深を使う地理3D、必要時だけの参照データコンテキスト、描画行数上限、インタラクティブHTML書き出しを追加した。アップロード4Dの専用入口として維持する。
- 整理: 全Pythonソース、補助ツール、テストの先頭ヘッダーを統一。既存のモジュール説明を保持した上で、実行可能なPython 3指定、UTF-8指定、既知の作成日・著者、または作成情報が未記録の場合の保守担当者、最終更新日を明示する形式へ整えた。
- 変更: Salinity-d18O RelationshipとCustom Parameter Plot betaの選択データ用近似直線、Isotope & Hydrographic MappingのScatter／Contour計算を、Data filteringで選択された参照＋`Uploaded data`のローカル統合DataFrameから作成するよう変更。アップロード点だけを選んだ場合も計算対象となる。MappingのContourは、3点未満または共線・重複地点で線形補間できない場合、最近傍補間へ安全に切り替えてエラーを防ぐ。アップロード点の最前面再描画は維持する。
- 改善: Vertical Section Visualizerを以前のIntegrated方式へ復帰。Data filtering → Select sub-datasetに`Uploaded data`を表示し、ここで選択された場合は、有効なアップロード行を共通フィルターに通した上で既存データとローカル統合し、断面投影・補間・等値線・観測最深値による海底フォールバックへ反映する。選択解除すると断面計算・表示の両方から外れる。最大有効行数の安全制限は統合後の断面入力に適用する。
- 修正: Vertical Section Visualizerで`Uploaded data`だけを選択した場合に、実データがあっても「no data found」になる問題を修正。共通フィルターへ参照＋アップロードのローカルDataFrameを渡すようにし、アップロードに任意列がない場合も安全な既定範囲でフィルターを初期化する。断面描画には引き続き有効な経度・緯度・水深・対象値が必要。
- 改善: Vertical Section Visualizerで`data found`総数の横に、共通フィルター通過後の`Uploaded data`件数を括弧書きで表示するようにした。
- 改善: Salinity-d18O Relationship、Isotope & Hydrographic Mapping、T-S Diagram、Custom Parameter Plot beta、Depth Profileにも、参照＋アップロードのローカルDataFrameによる共通Data filteringを展開。各ページのSelect sub-datasetに`Uploaded data`を表示し、選択されたアップロード行へ共通フィルターを適用する。元ファイルは変更しない。Mappingのコンター補間は、計算された分布面を意図せず変えないよう、アップロード行を引き続き含めない。
- 改善: アップロード対応の全図で、ユーザーアップロード行を常に最前面へ描画するよう統一。特にVertical Sectionでは、補間入力へ統合した場合も、断面点を最後の輪郭付きトレースとして再描画する。
- 改善: Depth Profileのアップロードマーカー既定値を140から10へ縮小し、最小値を1に設定。密なアップロードプロファイルも控えめな点サイズから開始し、サイドバーでの手動調整は維持する。
- 修正: Depth Profileでアップロードデータだけを選択した場合、参照行が0件でも有効なアップロード行があればプロファイル描画へ進むようにした。31・32・34・35・37・53の全ページでアップロード単独選択AppTestを追加し、Salinity-d18O Relationshipでも参照行がない場合は選択参照データ用の回帰を安全にスキップするよう修正。
- 追加: ネイティブオーバーレイ対応の全ページ（31、32、34、35、37、53）の共通Data filteringフォーム内に`Uploaded data`項目を追加。重ね描きの表示オン／オフと、年・月・位置・水深・塩分・同位体・水温の共通範囲をアップロード側だけへ任意適用できるようにした。アップロード行を参照データへ混ぜない方針は維持する。Vertical Sectionでは、この抽出後のアップロード行だけをA-B選択地図へ渡してから既存の最大3,000点制限を適用する。
- 追加: Vertical Section Visualizerで、選択中のtarget parameterについて有効値と欠損・不正値による除外件数を表示。既存の断面描画可能行数と合わせて確認できるようにした。A-B線を描くFolium選択地図にもアップロード地点を重ね、選択地図・Section Mapの両方で座標有効件数と除外件数を表示。
- 追加: Vertical Section Visualizerの色設定に、他ページと共通のEnvGeoカラーマップ選択、水平カラーバーの太さ・長さ・文字サイズ・目盛数の調整を追加。目盛は密集した斜めの小数表示ではなく、読みやすい丸めた数値を水平に表示するよう変更。
- 改善: Vertical Section Visualizerのデータソース選択を他ページと揃え、3つの選択肢を横並びの1行表示へ変更。
- 改善: Vertical Section Visualizerのサイドバーを他の可視化ページと統一。共通のユーザーデータアップロード3パネルを最上部へ移し、その次にDataset／Transect選択、Monthセグメント、海域プリセット、各範囲スライダー、上下Apply、抽出データ概要を備えた共通Data filteringフォームを配置。断面固有設定、海底地形、表示設定はその後へ整理。
- 追加: Vertical Section Visualizer beta（ページ53）を共通アップロードオーバーレイに対応。アップロードした経度・緯度・水深・選択中パラメーターを、現在のA-B測線corridorまたはAxis-based座標へ投影し、断面図と位置図の最前面に識別可能なマーカーで表示。参照データのフィルター、断面補間、海底推定には混入しない。Integrated Visualizerでページ53をネイティブ対応ページに登録し、単独・埋め込みAppTestを追加。
- 確認: ページ53対応、サイドバー統一、カラーバー設定追加後、Streamlit 1.42基準環境でpytest 87件、Streamlit 1.63環境で対象アップロードAppTest 12件の合格を確認。
- 改善: アップロード地点の地図hoverで、Year、Month、Cruise、Stationや任意の実験列を含む利用可能なメタデータを表示するよう拡張。品質確認用の内部列は表示せず、極端に横長な表で地図が重くならないようhover内容には上限を設けた。
- 追加: `month`、`sampling_month`、`sample_month`、`月`をMonth列の自動認識候補へ追加。Depth Profileにも変更可能なMonth列対応を加え、列名が異なるアップロードデータでも月別色分けを維持できるようにした。
- 追加: 共通のアップロードマーカー設定に、必要なページだけ表示できる線設定を追加し、Depth Profileで有効化。既存の点線・太さ2.0を初期値として維持したまま、線幅とDotted/Dashed/Solid/Dash-dotを変更できるようにした。
- 追加: Depth Profileにアップロードデータ品質確認エクスパンダーを追加し、他のアップロード対応ページと同様にプロファイル図の上へ配置。
- 改善: Custom Parameter Plot betaで、アップロードデータだけに含まれる数値列を軸に選べるようにした。選択した共有色分け列が欠損する行は除外せず固定色で表示し、図サイズ・フォントサイズ・目盛数の設定を見渡しやすい2列レイアウトへ整理。
- 確認: 5つのアップロード対応ページ、Integrated内の所有権、Depth Profileの線設定、アップロードのみのCustom Parameter Plot軸を対象にAppTestを拡充。Streamlit 1.42基準環境でpytest 83件、Streamlit 1.63環境で対象AppTest 8件の合格を確認。

### 2026-09-21

- 修正: Integrated Visualizerの`uses_native_upload_overlay`判定が、T-S Diagramだけでなく、独自のアップロードパネルを持つ全ページ（Salinity-d18O Relationship、Isotope & Hydrographic Mapping、T-S Diagram、Custom Parameter Plot beta、Depth Profile）を正しく認識するように修正。修正前は、これら他ページをIntegratedの「Full existing page」モードで開くと、アップロード済みデータが旧`load_isotope_data`差し替え経由で参照データへ無断で混入し（Mappingページではコンター補間にも影響）、さらにページ側の独自アップロードパネルが二重表示されていた。`NATIVE_UPLOAD_OVERLAY_PAGES`が実際に`envgeo_user_data.render_upload_panel`と`INTEGRATED_EMBEDDED_PAGE_KEY`判定を持つページと一致し続けることを確認する回帰テストを追加。
- 追加: Custom Parameter Plot betaをIntegrated VisualizerのFull-existing-pageワークフロー一覧へ登録。実装済みのアップロードオーバーレイが単独ページだけでなくIntegrated経由でも利用できるようにした。
- 修正: Depth Profileで、必須列が対応済みであればアップロードオーバーレイの件数キャプションを常に表示するようにした。アップロード行が全て除外される場合（Xパラメーターまたは水深が欠損・不正）でも、何も表示しないのではなく「0 / N plotted (N excluded due to missing values)」と表示し、他のアップロード対応ページと挙動を揃えた。
- 追加: Isotope & Hydrographic Mapping（ページ32）に共通アップロード位置オーバーレイを追加。経度・緯度列（唯一の必須ロール）を自動認識または手動対応し、現在選択中のパラメーター（d18O・dD・d-excess・Salinity・Temperature）が利用できる場合は既存カラーバーで色付け、なければ固定色でフォールバック。Scatter MapとContour Mapの両方に最前面（zorder=10）の輪郭付きマーカーを描画し、griddata補間には混入しない。Plotly Sampling Location MapにはScattermapboxオーバーレイを追加し、自動表示範囲にアップロード地点を含める。アップロードデータがある場合は品質確認エクスパンダーを表示。
- 追加: Salinity-d18O Relationshipの採水地点地図にも共通アップロード位置オーバーレイを追加。最前面の輪郭付きマーカー、d18O共有色または固定色、地図範囲への反映、位置情報がない場合の説明に対応。
- 修正: T-Sなどの個別ページで自動認識済みアップロード列を再確認した際、既存の品質フラグが消去される問題を修正。既存フラグを保持し、手動列対応後に新しく見つかったフラグと統合するよう変更。
- 追加: 有効な経度・緯度がある場合、T-S Diagramの採水地点地図にもアップロード点を最前面で表示。輪郭付きマーカー、可能な場合のd18O地図カラースケール共有、固定色へのフォールバック、自動表示範囲へのアップロード地点反映に対応。
- 共通化: アップロード、変更可能な列対応、マーカー設定のサイドバーパネルを `envgeo_user_data.py` へ切り出し、各可視化ページにはページ固有の描画処理を残す構成へ移行。
- 追加: Salinity-d18O Relationshipに、Salinity・d18O列の自動/手動対応、既存カラーバー共有または固定色マーカー、品質確認、Matplotlib図の最前面重ね描画を追加。
- 試験: T-S Diagramのアップロードとマーカー設定の間に `Uploaded data columns` パネルを追加。自動認識結果を変更でき、未知の水温・塩分列はユーザーが明示的に選択できる構成にした。
- 追加: 元の試験的パラメーター列を残したまま標準列へ手動対応し、共通の数値化・品質判定を再適用する関数を追加。
- 方針: 各対象ページのアップロードを共通セッションへ登録し、アップロード元にかかわらずUser Data Validatorで同じ共通品質基準を確認できる構成を採用。全対象ページの重ね描画とValidatorの同等機能を確認した後にのみ、Integratedのアップローダーを廃止する。
- 変更: 稼働中の50m・110m海岸線データをExcelからCSVへ置き換え、`envgeo_utils.py` の共通ローダーから読み込む構成に統一。
- 整理: ローカル3D/4Dアップローダーの旧日本海岸線Excel直接読み込みを廃止し、10m・50m・110m・日本海岸線の旧Excelを作業領域の過去パーツへ退避。
- 方針: Shared-filter betaを独立したUser Data Validatorへ移し、個別可視化ページを正式ワークフローとして残す構成に整理。Integrated Visualizerは移行中の代替経路として維持し、移行完了後に非公開の開発アーカイブとする。
- 方針: 1回の変更を共通部品1つまたは個別ページ1つに限定し、代替実装のテストと画面確認が完了するまで現行機能を残す段階的移行原則を追加。
- 設計: `envgeo_utils.py` の巨大化を避け、共通アップロード処理とUIを仮称 `envgeo_user_data.py` へ切り出す方針を記録。

### 2026-09-20

- 追加: 前処理済みのユーザーデータを、同じStreamlitセッション内でIntegrated Visualizerと個別ページ間に共有できるメモリ内限定の保持機能を追加。
- 改善: CSV/Excel読み込み、アップロード前処理、テンプレート生成、品質フラグ行抽出、数値化、品質正規化、d-excess計算を `envgeo_utils.py` の再利用可能な関数へ集約。
- 試験: Temperature-Salinity Diagramに、ユーザーデータのアップロード、品質確認、マーカー調整、既存カラーバーを使う色分け、最前面への重ね描画を試験導入。
- 改善: T-S Diagramのアップロードとアップロード点の表示設定を、参照データのフィルター・図設定と分け、サイドバー最上部の2つの折りたたみに集約。
- 修正: Integrated Visualizer内でT-S Diagramを開いたときのアップロードUI重複と二重描画を防止。ファイル読み込みはIntegrated側、マーカー設定と重ね描画はT-S側が担当する構成に整理。
- 文書: 個別ページを正式ワークフローとして残すIntegrated Visualizerの設計と移行手順を、英語・日本語の専用方針文書に記録。
- 追加: 経度、緯度、水深、水温、塩分の明確な日本語列名を自動認識候補に追加。
- 確認: アップロード関連テストを拡充し、pytest 65件の合格と、共有アップロードデータの有無両条件でT-S DiagramのAppTest成功を確認。

### 2026-09-19

- 変更: Python 3.10〜3.12、Streamlit 1.42〜1.63の互換性改善サイクルとして、開発バージョンを1.3.1へ更新。
- 変更: Plotly 5.24をリリース基準として維持し、テストサイト用のStreamlit対応範囲を1.42〜1.63に設定。
- 修正: Correlation OverviewとSalinity-d18O Relationshipで、GeoAxesへの明示描画、Figureの明示保存・解放を行い、Matplotlib/CartopyのFigure状態が混在する問題を解消。
- 改善: Streamlitサーバーログを読みやすくするため、Correlation Overviewの調査用`print()`出力を無効化。
- 修正: Custom Parameter Plotの軸・カラー範囲の状態をデータソースごとに分離し、データセット切替時の自動範囲設定を復元。
- 修正: Streamlit Cloudで発生したMatplotlib数式ラベルの解析エラーを避けるため、Custom Parameter Plotの同位体ラベルをUnicode表記へ変更。
- 改善: Vertical Section Visualizerのページタイトルサイズを、他の主要可視化ページと統一。
- 方針: Plotly 5.24環境のままMapLibre APIへ移行し、同じコードをPlotly 6.7、7.1で検証する段階的な移行方針を採用。
- 方針: 共通処理と段階的テストを通じて、各個別ページへメモリ内限定のユーザーデータアップロード・重ね描きを追加する長期計画を確定。
- 方針: Correlation Overviewは手書きの探索ワークフローを残すアーカイブ表示ページとし、新機能・アップロード対応の対象から外す。
- 改善: 適用ボタンの押下が必要な設定は赤字、自動反映される設定は青字のキャプションで区別し、サイドバーの更新方法を明確化。
- 変更: Interactive 3D/4Dの図スケール設定とIsotope & Hydrographic Mappingの地図表示設定を自動反映に統一し、同一セクション内に手動適用と自動反映が混在する状態を解消。
- 試験: Interactive 2D/2.5D図にレスポンシブ表示を追加。PCでは最大850 pxを維持し、狭い画面では利用可能な幅まで縮小する。
- 変更: 対話的なPlotly探索ページであることをStreamlitのページ一覧とリポジトリ上で明確にするため、現行の2D/2.5D・3D/4Dページのファイル名に `[Interactive]` を追加。

### 2026-09-18

- 検証: 検証済みのStreamlit 1.42環境を残したまま、Python 3.12.14 / Streamlit 1.63.0の独立したConda環境で互換性テストを開始。
- 確認: 依存関係に破損がなく、Seawaterは57件合格、Earthquakeは9件合格・4件スキップとなり、新環境でSeawater Homeが正常起動することを確認。
- 検証: Plotly 7でMapbox系APIが削除されたことを対話的地図エラーの主因として整理し、Streamlit 1.63 / Plotly 5.24.1の比較環境を追加。移行方針と試験結果を専用の開発メモへ記録。
- 改善: Streamlitの全幅表示とPandas future optionに共通の互換処理を追加し、Streamlit 1.42対応を維持しながら反復する非推奨警告を解消。
- 確認: Streamlit 1.42・1.63の両環境でSeawaterの57テストが合格し、1.63では全ページが初期表示できることを再確認。

### Version 1.3.0 簡潔まとめ - 2026-09-11

- 公開テストに向けて、ページタイトル、サイドバー見出し、地図案内、図調整まわりのUI文言を整理。
- d18O、dD、d-excess、塩分、水温、水深、緯度、経度など、海水データの可視化パラメーター選択肢を拡充。
- 共通の海域プリセット、APIキー不要の地図背景、cmocean/EnvGeo カラーマップ、色分け操作の整理により、地図・Plotly 可視化を改善。
- 統合 beta ワークフローで、アップロードデータの重ね描き、同一カラーバー利用、表示スタイル調整、品質チェック概要を追加・改善。
- 不適切な水深・水温・塩分値の品質チェック処理を整備し、NaN変換後も元の値を確認できる品質フラグ列を追加。
- d-excess 計算、保存ファイル名生成、UIラベル、地図スタイル、カラーマップ、抽出データ概要などの共通処理を `envgeo_utils.py` に集約。
- 環境診断のCSV/PDF書き出しと、抽出データ統計のCSV書き出しに対応。
- 将来の公開リリースに向けて、README、日本語README、更新履歴、リポジトリ構成を整理。
- 公開構成、データ読み込み、品質ルール、保存ファイル名、主要ユーティリティに関する pytest を拡充。

### 2026-09-17

- 改善: Interactive 2D/2.5Dおよび3D/4D VisualizerはPlotlyによる対話的なデータ探索用であり、論文・プレゼン向けの静的図は対応する個別ページで作成することを画面上に明記。
- 文書: ローカル開発方針を確認しやすいように `TODO_Japanese.md` を追加し、英語版と日本語版を相互参照できるようにした。
- 整理: Earthquakeの稼働中実装は専用アプリで管理する方針に合わせ、`91_EnvGeo_Earthquake.py` を専用サイトへの軽量な案内ページへ整理。

### 2026-09-16

- 変更: 旧3D/4Dページを `Interactive 2D/2.5D Visualizer` と `Interactive 3D/4D Visualizer` に整理し、ページファイル名も短めに変更。
- 追加: Interactive 2D/2.5D Visualizer に `dD-δ18O relationship` と `Custom 2D/2.5D plot beta` を追加し、Box/Lasso 選択と対応する採水地点マップの連動表示を再利用できるようにした。
- 追加: Custom 2D/2.5D plot に単色表示を追加し、純粋な2D散布図としても、色分け付き2.5D散布図としても使えるようにした。
- 変更: 2D/2.5D ページのファイル名を `03_2Dplus_Visualizer.py` に変更し、Custom plot の色分けパラメーターとカラーマップを横並びに整理。初期表示は単色ではなくデータパラメーターによる色分けにした。
- 追加: 4D Visualizer の custom view に `Full custom X-Y-Z-color` を追加し、X/Y/Z軸と色分けパラメーターをすべて選択できるようにした。
- 改善: 3D/4D Visualizer で、map-depth のスケール設定が Fig.3-Fig.6 用であることと、採水地点マップの詳細設定が別物であることが分かるように文言を整理。
- 改善: データ表の用語を整理し、サイドバーで抽出された結果は `Filtered dataset`、Plotly の Box/Lasso で選択した結果は `Box/Lasso-selected dataset` として区別。
- 改善: 外部コードレビューの指摘をもとに、`st.radio()` の不要な `args`、空の `else` ブロック、関数内 import、意味のない uploaded marker colorscale 設定など、挙動を変えにくい範囲を整理。
- 準備: Claudeレビュー由来の今後の整理項目として、データソース選択、地図自動ズーム、月表示、XY散布図、古い変数、アップロードデータ読み込み方式の共通化を `TODO.md` に記録。
- 改善: 全ファイルClaudeレビューをもとに、空データ判定のbool比較、4Dの未使用変数、Custom plotの除外件数、未使用の月表示変数、Vertical Sectionのカラースケール範囲とimportエラー処理など、低リスクな範囲を追加整理。
- 準備: 将来の論文公開・パッケージ化に向けて、研究利用実績の引用、論文図、パッケージ公開、開発用requirements、依存バージョン指定、今後の共通化項目を `TODO.md` に記録。

### 2026-09-14

- 修正: Isotope & Hydrographic Mapping ページで Map Center を変更した際、Streamlit Cloud の Cartopy で全球に近い経度範囲が NaN になって落ちる問題を回避。
- 修正: Isotope & Hydrographic Mapping ページで陸地塗りつぶしの輪郭線と海岸線が重なり、海岸線が二重に見える問題を修正。
- 追加: Isotope & Hydrographic Mapping ページの Map display settings に `Region preset` を追加し、フィルタ済みデータを変えずに図の表示範囲だけ切り替えられるようにした。
- 改善: Isotope & Hydrographic Mapping ページで、地図表示パラメーター選択を Map type の横に移動し、重複していた小さなパラメーター caption を削除。
- 試験: Custom Parameter Plot beta のサイドバー折りたたみ表示を試したが、現在のフィルタUIでは expander の入れ子が適さないため、通常の bordered container 表示に戻した。
- 改善: 共通の地図案内文を、サイドバーで Map center、表示範囲、カラーマップ、図設定を調整できることが分かる表現へ変更。
- 追加: 3D Visualizer の Plotly 図で、`Color filtered` の横にカラーマップ選択を追加し、散布図と対応する地図の両方に反映。
- 追加: 3D Visualizer の塩分-d18O Plotly 図に、任意表示の近似直線と、式・相関係数を小さく表示する情報ボックスを追加。
- 変更: 試験後、3D Visualizer の Temperature-Salinity 図では近似直線を表示しない構成に戻した。
- 修正: 3D Visualizer で近似直線を追加しても、Box/Lasso 選択による対応採水地点の地図ハイライトが機能するようにした。
- 追加: 既存の Fig.1-Fig.6 を温存したまま、4D Visualizer に `Custom 4D plot beta` を追加。
- 追加: Custom 4D plot beta に、`Salinity-d18O-[custom]-[custom]`、`T-S-[custom]-[custom]`、`Lon-Lat-depth-[custom]` のテンプレートを追加。
- 改善: `Lon-Lat-depth-[custom]` は地図系テンプレートとして扱い、Fig.3-Fig.6 と同様に、地図中心に合わせた経度、海岸線、地理的な縦横比を反映するようにした。
- 削除: 4D Visualizer 画面上の実装説明寄りの custom beta caption を削除。
- 追加: 共通 Data filtering サイドバーに `Area filter preset` を追加し、既存の海域プリセットから Longitude / Latitude フィルタの初期範囲を選び、その後スライダーで微調整できるようにした。
- 改善: 4D Visualizer のメイン表示選択、custom view 設定、map-depth 設定、カラーバーレンジ、採水地点マップまわりのUI文言を整理。
- 改善: 3D Visualizer、T-S、塩分-d18O、同位体・海洋環境マッピング、Depth Profile、Custom Parameter Plot の画面表示文言を整理し、地図ラベル、Map style、色分けパラメーター、背景データ表示、選択データ表の表現を統一。
- 改善: T-S、塩分-d18O、Depth Profile、同位体・海洋環境マッピング、Custom Parameter Plot で、2D図のダウンロードボタンを対応する図の直下に移動。
- 追加: 色分けパラメーター、背景データ表示、回帰線、Map style、4D view、Profile parameter など、主要な操作項目に短い help テキストを追加。
- 修正: Depth Profile の保存画像で、長いフィルタ条件入りタイトルがはみ出しにくいように、タイトルの折り返し幅と上部余白を調整。
- 改善: Depth Profile の図幅・図高さ設定を、2値スライダーから個別の数値入力へ変更し、より細かく調整できるようにした。
- 改善: 図サイズ、フォントサイズ、目盛数、マッピングページのカラーバーフォントサイズなど、精密な再現性が必要な図設定を数値入力中心に整理。
- 改善: 英語版・日本語版 README を更新し、現在のページ構成、beta/ローカル開発ページの位置づけ、環境診断ツール、ユーザーデータ機能の現状、再現性に関する表現を整理。
- 追加: `docs/README.md` と `docs/release_checklist.md` を追加し、公開前確認、Streamlit公開、GitHubリリース、Zenodo、内部計画メモをトップREADMEとは別枠で管理できるようにした。
- 追加: `docs/testing.md` と `docs/testing_Japanese.md` を追加し、現在の pytest 群の内容、テスト範囲、限界、今後の拡充方針を公開向けに説明。
- 追加: `docs/manual/` と `docs/manual_Japanese/` に、全体概要、共通フィルタ、各ページ別の詳細マニュアル骨組みを英語版・日本語版で追加。
- 改善: `docs/testing.md` と `docs/testing_Japanese.md` を公開向けのテスト説明に整理し、内部計画メモを外した。
- 準備: 個別ページへのユーザーデータアップロード対応、Streamlit 更新後の submit button key 対応、Integrated Visualizer 中心の公開方針、独立 3D/4D uploader の非公開・開発用候補化を ToDo に記録。

### 2026-09-11

- 変更: 複数の同位体・海洋環境パラメーターを地図表示するページになったため、`32_d18O_mapping.py` を `32_Isotope_Hydrographic_Mapping.py` に変更し、ページタイトルを `Isotope & Hydrographic Mapping` に変更。
- 変更: Depth Profile ページは dD や d-excess など複数パラメーターに対応したため、ファイル名を `37_Depth_Profile_(T,S,d18O).py` から `37_Depth_Profile.py` に変更。
- 追加: Custom Parameter Plot beta ページに `Size contrast` を追加し、マーカーサイズ差をより強調できるようにした。
- 追加: Custom Parameter Plot beta ページで、カラーバー用のカラーマップを選択できるようにした。
- 追加: Custom Parameter Plot beta ページに、凡例表示のオン/オフと回帰線表示のオン/オフ設定を追加。
- 追加: Temperature-Salinity Diagram ページで、背景データ表示の横に凡例表示のオン/オフ設定を追加。
- 改善: README から内部のプロジェクト管理メモを削り、公開向けのセットアップ、使い方、データ、引用案内を中心に整理。
- 修正: テスト公開時に古い `envgeo_utils.py` が残っていてもUIラベルで落ちにくいよう、主要ページにフォールバック文言を追加。
- 変更: Salinity-d18O Relationship ページの背景全データ表示の初期値を `No` に変更。
- 追加: Salinity-d18O Relationship ページに、図サイズ、目盛本数、フォントサイズを数値入力で調整する機能を追加。
- 追加: Salinity-d18O Relationship ページで、フィルタ後データ点を任意パラメーターで色分けし、カラーバー表示できるようにした。
- 変更: 画面上の図・地図見出しから実装寄りの `Auto-Zoom` 表記を削除。地図の連動表示機能自体は維持。
- 変更: 3D Visualizer の Plotly 図の色分け操作をラジオボタンから `Color filtered` セレクターへ変更し、選択可能なパラメーター候補も拡充。
- 改善: サイドバーと地図表示まわりに残っていた装飾つきの古い案内文を、簡潔な共通UI文言へ整理。
- 改善: 図調整まわりの文言を整理し、古い赤字の地図範囲説明を控えめな共通 caption に変更。サイドバー見出しも共通ラベルに統一。
- 改善: 図のダウンロード用ファイル名の整形処理を `envgeo_utils.py` の共通関数に集約し、主要な作図ページに適用。
- 変更: Correlation Overview ページの画面タイトルを `Compiled figs` から `Correlation Overview` に変更。
- 追加: `35_Custom_Parameter_Plot_beta.py` を追加。T-S図をベースに、X軸、Y軸、色、マーカーサイズを任意の数値パラメーターから選べる試験的な2Dプロットページとして作成。
- 変更: Temperature-Salinity Diagram と Depth Profile ページで、フォントサイズと目盛本数の2値スライダーを個別の数値入力に変更。
- 修正: 現在のアプリおよび各ページのバージョン表示を `1.3.0` に統一。
- 追加: Depth Profile ページの横軸候補に dD と d-excess を追加し、欠損除外数の表示と選択パラメーターによる地図色分けに対応。
- 変更: 同位体・海洋環境パラメーターの地図表示ページを整理し、d18O、dD、d-excess、塩分、水温を選択して地図表示できるようにした。
- 追加: Temperature-Salinity Diagram ページで、フィルタ後データを水深、緯度、経度、年、月、d18O、dD、d-excess などで色分けできるようにした。
- 追加: Temperature-Salinity Diagram ページで、選択した色分けパラメーターごとにカラーバーレンジを調整できるようにした。
- 追加: Temperature-Salinity Diagram ページで、図の縦横サイズ、目盛本数、フォントサイズを調整できるようにした。
- 変更: Temperature-Salinity Diagram ページの T-S colormap 選択を外し、色分けパラメーターとカラーレンジだけを調整するシンプルな構成にした。
- 変更: Temperature-Salinity Diagram ページの背景全データ表示の初期値を `No` に変更。

### 2026-09-10

- 追加: 同位体・海洋環境パラメーターの地図表示ページの Matplotlib 図で、カラーバーの太さ、長さ、フォントサイズを調整できるようにした。
- 改善: HomeのMainタブ導線、About本文、Data Sources見出し、Manualの開始案内を、Core Dataset / Reference Datasets の考え方に沿って整理。
- 改善: Home/About/Manual の英語表現を、データセット範囲、推奨端末、図の利用・引用案内が伝わりやすい表現へ修正。
- 改善: 統合 beta ページの Map タブを `st.fragment` 化し、地図設定変更時にページ全体が再実行されにくい構成へ変更。
- 改善: 統合 beta ページの Map タブで、左側に色設定とRegion preset、右側1/3幅にMap Styleを置く二段レイアウトへ調整。
- 改善: 統合 beta ページの Shared-filter beta タブ名とタブCSSを、earthquake Advancedに近い見分けやすい表示へ変更。
- 追加: `Filtered dataset (CSV)` の下に、品質フラグの判定基準を小さな注記として表示。
- 追加: `Details and statistics of filtered data` に、フィルタ条件・フィルタ後データ別件数・行数・品質フラグ数・概要統計をCSVで書き出す機能を追加。
- 変更: CARTO basemapのAPI key必須化に対応するため、共通地図スタイルの標準背景を `carto-positron` からAPIキー不要の `open-street-map` へ変更。
- 追加: 環境診断ツールに、実行環境・依存パッケージ・主要ファイル確認結果をCSV/PDFレポートとして書き出す機能を追加。
- 変更: 環境診断用 Streamlit ツールの実体を `tools/env_check_streamlit.py` に置き、ローカル開発中は `pages/99_Environment_Check.py` からサイドバー表示できる構成に整理。
- 変更: `requirements.txt` を現在の Anaconda `envgeo_st142_py310_plotly5` 環境に合わせて更新し、Python 3.10系で確認済みの依存関係として整理。
- 追加: 共通海域プリセットを拡充し、日本近海、黒潮・親潮、北太平洋、熱帯太平洋、インド洋、大西洋、地中海、北極海、南大洋セクターなどを選択できるようにした。
- 変更: 同位体・海洋環境パラメーターの地図表示ページの初期カラーマップを元の `Jet` に戻し、EnvGeo と cmocean の選択肢は残した。
- 追加: 同位体・海洋環境パラメーターの地図表示ページで、Matplotlib/Cartopy地図とPlotly Mapbox地図の両方に cmocean / EnvGeo カラーマップ選択を追加。
- 変更: 海洋データ向けの cmocean カラーマップ候補を正式採用しつつ、既存図との連続性のため初期値は `EnvGeo variable default` のままにした。
- 追加: Plotly図で使う共通カラーマップ選択ヘルパーを追加。
- 追加: 最新版作業フォルダから 4D Visualizer と 3D/4D Uploader の改訂版を取り込み、Correlation Overview と Vertical Section Visualizer を採用候補ページとして追加。
- 追加: `lon`, `lat`, `Depth`, `Temp`, `S`, `delta18O`, `delta_D` など、アップロードデータでよくある列名の別名を標準列名へ自動変換する機能を追加。
- 改善: 統合 beta ページの簡易表示で、数値列のPlotlyカラースケールをEnvGeo-Seawater共通関数に揃えた。
- 追加: 統合 beta ページの Summary、Upload、Quality タブに、アップロードデータの品質チェック結果を表示するようにした。
- 改善: 統合 beta ページの塩分-d18O図で、カラーバー比較に使える数値列をカテゴリ列より先に表示するようにした。
- 追加: 統合 beta ページに Map marker offset のヘルプ説明と、アップロードデータ重ね描き用のマーカー枠幅コントロールを追加。
- 追加: 統合 beta ページの Map、T-S図、塩分-d18O図で、選択中の色付け列が数値列の場合に、アップロードデータを同じカラーバーで色付けできるマーカーカラーモードを追加。
- 修正: 統合 beta ページのT-S図と塩分-d18O図で、アップロードデータの重ね描きをWebGLトレースにし、密な参照データより見えやすくした。
- 追加: 統合 beta ページで、アップロードデータのマーカーサイズ、色、形、透明度、Mapboxでの最前面表示、必要時の地図上オフセットを調整できるようにした。
- 追加: 共通の海域地図プリセットを追加し、統合 beta ページの Map 表示から選択できるようにした。
- 改善: 共通サイドバーの抽出データ概要に、行数、品質フラグ件数、d18O、dD、d-excess、塩分、水温、水深のパラメータ統計を追加。
- 追加: `90_Integrated_Visualizer_beta.py` を、既存ページ互換モードと共通フィルタ beta モードを持つ試作統合ページとして追加。
- 追加: 統合 beta ページに、選択した既存可視化ワークフロー、地図、T-S図、塩分-d18O図、任意列の2D/3Dプロットで使えるユーザーデータアップロード機能を追加。
- 削除: 独立版 3D/4D uploader はアップロード起点の別ワークフローであるため、統合 beta ページのワークフロー選択肢から外した。
- 変更: 共通アプリバージョン情報を `1.3.0` に更新。
- 追加: `envgeo_utils.py` に、品質チェックと d-excess 計算の日本語説明を追加。
- 追加: 不適切な水深、水温、塩分値を扱うための再利用可能な品質ルール情報を追加。
- 変更: d-excess 計算を `envgeo_utils.py` に集約し、複数の Streamlit ページで再利用できるようにした。
- 追加: NaN変換後も元の不適切値を確認できるよう、品質フラグ列を追加。
- 準備: 将来の公開リリースに向けてリポジトリ構成を整理。
- 変更: 以前の独立した about ページを `home.py` に統合。
- 変更: 退役したナビゲーションページ、重複ページ、古い beta ページを現在のソースツリーから除外。
- 追加: `.gitignore` を追加し、`.DS_Store`、`__pycache__`、`.pytest_cache` などの生成ファイルを整理。
- 追加: 日本語版 README を追加。
- 改善: README とアプリ更新履歴の公開向け表現を簡潔に整理。

## 1.0.1 - 2026-03-24

- 改善: EnvGeo-Seawater の公開リリースに向けて、安定版 Streamlit アプリ構成を改善。
- 変更: home、about、データソース、マニュアル、更新履歴、日本語情報ページを更新。
- 準備: 将来の公開リリースに向けたリポジトリ資料を整備。

## 1.0.0 - 2026-03-18

- 変更: 海水同位体・水文データ可視化アプリを大幅更新。
- 追加: 3D/4D、2Dマッピング、T-S図、深度プロファイル、塩分-d18O ワークフローを更新。
- 改善: データフィルタリング、図の出力、データソースを意識した表示を改善。

## 0.2.0 - 2026-02-18

- 変更: 統合 Streamlit アプリを pre-1.0 として大幅更新。
- 改善: ページ構成と可視化ページの挙動を改善。

## b20 - 2024-12-14

- 追加: Excelアップロードとカスタムプロット機能を追加。
- 追加: 追加文献に基づくデータセットを拡張。
- 改善: 可視化ページの性能と使いやすさを改善。

## Public release - 2024-05-15

- 公開: Streamlit アプリを公開。

## Maintenance - 2023-07-22

- 修正: 一般的な不具合を修正。

## b03 - 2023-05-22

- 追加: EnvGeo-Seawater アプリの初期 pre-release 版を追加。
