# 同位体・水文マッピング

## このページでできること

δ¹⁸O、δD、d-excess、塩分、水温などの同位体・海洋環境パラメーターを地図上に表示します。

## 基本操作

1. 参照データソースを選び、サイドバーで絞り込み条件を設定します。
2. 必要に応じて**Uploaded data overlay**からセッション限定データをアップロードします。アップロード地点を地図に表示するには、経度・緯度の列割当が必要です。
3. 地図に表示するパラメーターと、**Scatter Map**または**Contour Map**を選びます。
4. 条件を変更した後に**Apply settings**を選びます。
5. メイン画面の**Static map controls**で地図中心、表示範囲、カラーマップ、色範囲、カラーバーを調整します。
6. 静的なパラメーター地図と、インタラクティブな採水地点地図を確認します。
7. PNGを保存します。観測点だけの地図では **Download Observation Map** を使います。

Mappingで津軽海峡観測だけを表示するには、**Choose datasets**で**Around Japan**、**Reference / Citation**で**Wakita et al. (2023)**を選びます。CISE-LOCEAN V6は**EnvGeo + Global**の**Global (CISE-LOCEAN V6)**で選べます。両方のフィルターを同時に適用しても、新しいサブデータセットで利用できる出典の選択は維持されます。

同梱データの件数は水深・観測時期などで絞り込む前の件数です。絞り込み後の観測と描画への採否は、参照CSVで確認できます。

## 不明値の扱い

既定の **Include unknown values** は不明値を含めます。**Require known values for selected fields** を選ぶと、**Fields for the missing-value policy** で指定した観測年・月、水深、水温が不明な行を除外できます。項目を指定したら **Apply settings** で適用します。この方針は他のデータフィルターの後に適用されます。

**Missing-value decisions** では、この判定まで進んだ行の件数と採否の理由をCSVで確認できます。絞り込み、観測点の表示、補間への使用は別々の判定です。設定JSONには欠測方針と対象項目を保存し、該当項目のない旧JSONでは既定の「不明を含める」が適用されます。

## 地図の種類

- **Scatter Map**：利用可能な各観測値を、その地点にプロットします。
- **Contour Map**：利用可能な経度・緯度・パラメーター値を格子へ補間し、観測点を重ねて表示します。絞り込み後の同一座標の値は補間入力だけで平均します。観測点とCSVには元の観測を残します。線形補間で面が描けない場合は観測点だけを表示し、**Download Observation Map** でPNGを保存できます。

Mappingを開いたとき、散布図とコンターの **Water Depth (m)** はどちらも0〜10 mから始まります。手動で指定した範囲や設定JSONから復元した範囲を優先し、地図の種類を切り替えてもその範囲を使います。目的の深度層に合わせて範囲を絞ってください。水深不明の点を除くには、**Require known values for selected fields** を選び、対象を **Water depth** にします。コンターの補間では、水深不明の行を常に除き、絞り込み後に残った同一座標の値を水深が異なる場合も平均します。アップロードデータに有効な水深が見つからない場合は、サイドバーの **Uploaded data columns → Depth (Depth_m)** で単位がmの元列を指定してください。

## 主な設定

- **Mapped parameter**
- **Map type**
- **Map center**
- **Colormap**
- **Map longitude / latitude range**
- **Colorbar range**
- **Colorbar thickness / length / font size**
- **Map controls / Map style**

静的地図の**Legend**では凡例の表示・非表示と位置を選べます。初期設定は非表示で、同梱点とアップロード点がある場合は凡例で区別できます。

## 出力

- Scatter map
- Contour-style map
- Sampling Location Map
- ダウンロード可能な地図画像
- フィルタ後データ表
- アップロードデータの品質確認と前景重ね描き（使用時）

## 設定の保存と復元

1. フィルターを変更した場合は **Apply settings** を押して画面の更新完了を待ちます。**Save mapping settings** の **Export current settings as JSON** を押し、表示された画面からダウンロードします。ファイル名には準備時刻をUTCで記録します。
2. アップロードデータを使った設定を復元する場合は、先に元のCSVまたはExcelをアップロードします。サイドバーの **Restore mapping settings (JSON)** でJSONを選ぶと、条件が合う設定は一度だけ自動適用されます。再適用するにはJSONを外して選び直します。

JSONにはデータ選択・フィルター、地図の種類と描画項目、静的地図の範囲、配色、凡例とカラーバー、採取地点地図の背景、アップロード列の対応付けとマーカーを記録します。データの照合値とアプリのバージョン・コード情報も含みますが、**元データは含まれません**。元のファイルを保管してください。値、列、列順、行順が変わると復元できない場合があります。

設定が不正な場合、列・データセットが利用できない場合、データが一致しない場合、フィルターで0件になる場合は、理由を表示して自動復元を止めます。アップロードなしで保存したJSONを使う場合は、共有アップロードを解除してからJSONを選び直します。JSONが適用されない場合、以前に復元したフィルターと地図設定は残り、復元後に変更されている場合もあります。同梱データソースの切り替え後やアップロードの解除・再読込後に設定を戻すには、JSONを外して選び直します。**Clear restored filters and selected JSON** は復元フィルターとJSONの選択を解除し、現在の地図設定と共有アップロードは保持します。

アップロードを解除すると、配色に使う列や列の対応付けなど、アップロードに依存する地図設定が変わる場合があります。元に戻すには、元のデータを再アップロードし、選択中のJSONを外してから選び直してください。

コンターの補間格子や画像はJSONに保存しません。Contour Mapを復元すると、保存された設定と現在のデータ・コードから再計算します。静的地図の範囲は補間格子にも影響します。アプリのバージョンやコードの違いは案内され、依存ライブラリによっても結果が変わる場合があります。データ一致の表示は現在のフィルターや地図設定の比較ではありません。地点地図上で操作したズーム・移動・凡例の表示切替は保存されません。

### JSON復元後に絞り込みを変更する

条件が合うJSONは読み込み時に一度適用されます。その後は通常どおりフィルターを編集し、**Apply settings** で適用できます。復元された範囲は、変更するまで有効です。

1. **Reference / Citation** で出典を追加し、**Apply settings** を押します。現在の条件で追加した出典がすべて外れ、条件を広げると観測を含められる場合は、件数の直下に理由が表示されます。
2. **Review filters to widen** を開き、現在値と拡張後の候補を確認します。**Filters to widen** で変えたい条件を選び、**Widen selected filters (+… observations)** を押します。ボタンには、選んだ条件で追加出典から含められる件数が表示されます。
3. **Undo widening** を押すと、追加した出典の選択を保ったまま、拡張前の条件に戻ります。最新の結果をCSVで保存するには、変更後に **Filtered reference dataset (CSV)** を開き、CSVを準備し直してください。

![Horikawaを追加した直後のMapping。873件のままで、83件を含めるために広げられる6条件が表示されている。](../assets/images/mapping_json_restore_filter_review.png)

*開発用Cloudでの例。Wakitaの旧JSONで水深0〜50 mの873件を復元し、Horikawaを追加しても最初は873件です。航海・海域・測線、経度、緯度、塩分、δ¹⁸O、水温の6条件を広げると、同じ水深で956件になります。取り消すと873件に戻ります。*

現在の設定をテキストで保存するには、**Current settings (text)** を開き、**Prepare settings text** を押してから **Download settings (TXT)** を選びます。設定の復元にはJSONを使います。

**Exclude NASA GISS (X) from contour interpolation** は既定でオンです。この項目がない旧JSONを復元すると、既定のオンを適用した旨が復元欄に表示されます。保存時とコンターが変わる場合があります。該当する観測を補間に含めるには、**Static map controls** でオフにしてください。JSONにオン・オフが記録されていれば、その値を復元します。

外洋向けのコンターでは、**Static map controls → Exclude observations with coastal, freshwater or estuary notes from contour interpolation** を選べます。既定はオフです。オンにすると、NASA GISSの`(L)`付き観測と、対応する環境注記を持つCoralHydro2kの同梱観測を、同一座標を平均する前に補間から外します。加えて、出典にかかわらず採水環境の欄（`Vertical`）が `Coastal shallow water` の参照観測も補間から外します。画面に注記別の除外件数を表示します。観測点とCSVには元の観測値と注記が残ります。沿岸注記によって補間入力が0件になった場合は、観測点のみの図を表示します。設定はJSONに保存され、項目がない旧JSONではオフに戻ります。

## コンターCSVの読み方

`Used in interpolation = True` は、その観測値がコンターの描画に用いた地点値に寄与したことを示す。同一座標で採用された観測はすべて平均に寄与する。`Plotted` は静的地図でのマーカーの表示状態を示す。

| `Interpolation exclusion reason` | 意味 |
| --- | --- |
| `Missing or invalid coordinates or mapped value` | 座標または表示対象の値が欠測・無効。 |
| `Missing or invalid water depth` | 有効な水深がないため補間から除外。 |
| `NASA GISS source note (X)` | NASA GISSの原典注記に `(X)` があり、設定がオンのため除外。 |
| `NASA GISS environmental note (L)` | NASA GISSの`(L)`付き観測を環境注記の設定で除外。 |
| `CoralHydro2k environmental metadata` | 対応する環境注記を持つCoralHydro2kの観測を除外。 |
| `No contour area for linear interpolation` | 補間候補に入ったが、線形補間で描画できる面がなかった。 |

<a id="contour-zip"></a>

## コンターをZIPで保存する

**Contour Map**を描画し、**Save mapping settings**で **Prepare contour package (ZIP)** を押します。準備後に **Download contour package (ZIP)** を押して保存します。

条件を変えたら、最新の図を保存するためZIPを再準備します。準備ボタンの近くにある **What's in the ZIP? / ZIPの内容** からも説明を読めます。ZIPには `README.md` と `README_Japanese.md` が入ります。

| ファイル | 内容 |
|---|---|
| `figure.png` | 保存図。鉛直断面では選択したColorまたはLineの図です。 |
| `settings.json` | 図の作成に使ったフィルターと表示設定です。 |
| `grid.csv` | 格子節点1点につき1行で、座標と描画に使った最終値を収録します。空白は `is_finite` と `blank_reason` で確認できます。 |
| `observations.csv` | 絞り込み後の観測と、描画・補間での扱いを記録します。補間の採否は `Used in interpolation`、除外理由は `Interpolation exclusion reason` で確認できます。 |
| `interpolation_inputs.csv` | 実際に補間へ渡した座標と値です。水平コンターでは同じ地点の観測をまとめてから補間します。 |
| `manifest.json` | 準備時のUTC日時、描画ID、格子情報、各ファイルの照合値です。 |

`is_finite=false` で値が空欄の行は、その節点のコンター値が空白です。 たとえば `outside_support` は補間範囲外、`land_crossing` は陸横断判定による除外です。

## 注意点

- 補間に使うデータ、計算方法、制約の詳細は[Mappingのコンター計算メモ](../Mapping_Contour_Method_Japanese.md)を参照してください。
- **Exclude NASA GISS (X) from contour interpolation** は、同梱のNASA GISS観測の原典注記 `Notes` に含まれる文字列 `(X)` を判定します。NASA GISSは `X` を、著しく異常なデータや、閉鎖性のラグーンなどで得られた観測を示す注記と定義している。誤測定の可能性も含む。 設定はコンターの補間に適用されます。同じサイドバーフィルターの下では、観測点とCSVに元の観測と注記が残ります。[NASA GISSのデータベース注記](https://data.giss.nasa.gov/o18data/notes.html)
- Contour Mapは探索的な視覚化であり、独立に検証された連続場ではありません。描画された観測点、データ密度、選択された補間方法とあわせて解釈してください。
- コンター補間には有限な座標とパラメーター値が必要です。無効な座標や欠損値・無限大を含む行は補間から除外します。色分け値が無効なアップロード地点も、設定によっては点として表示できますが、補間には使いません。
- Map display settings は Data filtering とは別の表示範囲設定です。
- Static map controlsの**Fit region and uploaded locations**は、選択地域と有効なアップロード地点が収まるよう静的地図の範囲を調整します。データのフィルターは変更しません。
- 静的なScatter／Contour地図は同梱の海岸線・陸地データを使うため、実行時にNatural Earthデータをダウンロードしません。インタラクティブな採水地点地図では、外部タイルを使わない場合に**Coastline (offline)**を選びます。
- ブラウザからのアップロードは現在のStreamlitセッション内だけで扱い、参照データや常時読み込みの**User Excel data**を変更しません。
