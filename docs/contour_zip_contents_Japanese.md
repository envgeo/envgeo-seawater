### コンターZIPの内容

水平コンターまたは鉛直断面を1回準備するごとに、保存図と数値出力が同じZIPに入ります。まず `figure.png` で図を開き、`settings.json` で適用条件を確認できます。

| ファイル | 内容 |
|---|---|
| `figure.png` | 保存図。鉛直断面では選択したColorまたはLineの図です。 |
| `settings.json` | 図の作成に使ったフィルターと表示設定です。 |
| `grid.csv` | 格子節点1点につき1行で、座標と描画に使った最終値を収録します。空白は `is_finite` と `blank_reason` で確認できます。 |
| `observations.csv` | 絞り込み後の観測と、描画・補間での扱いを記録します。補間の採否は `Used in interpolation`、除外理由は `Interpolation exclusion reason` で確認できます。 |
| `interpolation_inputs.csv` | 実際に補間へ渡した座標と値です。水平コンターでは同じ地点の観測をまとめてから補間します。 |
| `section_axis.csv` | 鉛直断面のみ。格子の各列の横軸座標、海底深度、海底深度の取得状況を収録します。`col` で `grid.csv` と対応付けられます。 |
| `manifest.json` | 準備時のUTC日時、描画ID、格子情報、各ファイルの照合値です。 |

`is_finite=false` で値が空欄の行は、その節点のコンター値が空白です。たとえば `outside_support` は補間範囲外、`land_crossing` は水平コンターの陸横断判定による除外です。鉛直断面では、補間範囲外と海底下を別々の列（`outside_support`、`below_bottom`）に記録するため、両方に該当する節点を確認できます。海底深度が不明な列も別に記録され、その列に有限値が残る場合があります。
