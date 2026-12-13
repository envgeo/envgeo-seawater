# 深度プロファイル

## このページでできること

δ18O、δD、d-excess、水温、塩分のいずれかを水深に対して表示し、鉛直分布を確認します。
フィルタ後の参照データと、ブラウザから任意にアップロードしたデータを重ねて表示できます。

## 基本操作

1. 参照データを選び、Figure controls内で **Profile parameter** を選択する。
2. 必要に応じて CSV、XLSX、または XLS をアップロードする。プロファイルには選択した
   パラメーターと `Depth_m` が必要で、地図には座標があると便利です。
3. サイドバーで条件を設定し、**Apply settings** を選択して表示を更新する。
4. 未フィルタの背景データを表示するか選ぶ。
5. 水深範囲、横軸範囲、図サイズ、フォント、目盛数を調整する。
6. プロファイルと採水地点図を確認し、必要に応じて PNG 図をダウンロードする。

## 主な設定

- **Show background data**
- **Show figure title**
- **Show legend**
- **Legend font size / Legend position**
- **Profile parameter**
- **Color parameter / Colormap** — ３か月区分、単色、数値列のプロファイル平均、または分類項目で線を色分けします。経度は円平均を使います。
- **Depth minimum / maximum**
- **X-axis minimum / maximum**
- **Show points without connecting lines**
- **Profile distance limit (m)** — 明示的なプロファイルIDがない推定グループで、最初の採水点から許す最大距離。初期値100 m。時刻差だけでは自動分割しません。
- **Line width / Line style / Transparency (Filtered Plot)** — フィルター後の同梱プロファイルの線を調整します。
- **Point size / Show markers on profile lines** — 点の大きさと、接続された測定点のマーカー表示を設定します。アップロードの同梱データ一致設定にも反映されます。
- **Show inferred profiles (Around Japan and Global)**
- **Figure width / height**
- **Tick font size / Label font size**
- **X tick count / Y tick count**
- **Map controls / Map style** — 地図の色はプロファイル線の色分けに連動します。数値項目ではプロファイル平均と同じ色尺度を使い、色分け項目の欠損や分類の不一致は灰色です。アップロードの固定色設定も反映されます。
- **Show uploaded data without Month information** — 月情報が有効でないアップロード行を
  プロファイルに表示するかを設定します。
- **Uploaded data quality check** — 現在の品質フラグ条件に該当するアップロード行を表示します。

## 出力

- 深度プロファイル
- フィルター後に線が表示される各プロファイルの代表点を示す採水地点図。最浅点に有効な座標がなければ、有効な座標を持つ最も浅い点を使います。有効な座標がないプロファイルは地図から除外します。単独点の表示がオンの場合は、有効な座標を持つ単独点も表示します。背景プロファイルは対象外です。
- ダウンロード可能な PNG 図
- 現在の表示に使用したフィルタ後データを展開表示
- グループID・判定方法・描画状態を含む同梱・アップロードCSV。設定JSONを保存し、サイドバーの**Restore profile settings (JSON)**で内容確認後に復元できます。

## 注意点

- 選択したパラメーターと深度の両方が有効な数値である必要があります。dD と d-excess は
  欠損値が多い場合があり、除外行数が表示されます。
- 線はProfile／Cast IDや観測情報に基づいて区切り、一部の同梱出典では隣接行に基づく
  推定線を使用できます。異なる観測が結ばれる可能性もあるため、科学的な解釈の際は元データを確認してください。
- 判定条件、欠損値の扱い、限界は [Depth Profileの線の区切りと表示の判定メモ](../Depth_Profile_Grouping_Method_Japanese.md) を参照してください。
- グループIDは入力や行順、設定、コードの変更で変わるため、元の順序を保った入力と対応するコードをJSONとともに保管してください。JSONに元データは含まれませんが、出典情報や照合値が含まれる場合があります。
- ブラウザからのアップロードは、現在のブラウザセッション内だけで使用されます。参照データや
  永続的な **User Excel data** を変更するものではありません。
- ダウンロード図では、長いフィルタ条件タイトルを折り返して表示します。
