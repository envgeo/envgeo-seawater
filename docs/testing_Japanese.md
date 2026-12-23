# テストガイド

[English version](testing.md)

この文書は、開発用ソースの自動テストの内容と限界を説明します。テストは科学的な検討やブラウザでの目視確認を補助するもので、それらに代わるものではありません。

## テストの実行

リポジトリのルートで実行します。

```bash
python -m pytest -q test
```

必要なファイルだけを確認する場合は、例えば `python -m pytest -q test/test_depth_profile_grouping.py` と指定します。`test/conftest.py` は、テストからアプリの共通処理を読み込めるようにします。１つのテスト関数を複数条件で実行する場合があるため、関数数とテスト件数は一致しません。

開発版のCIはPython 3.10／Streamlit 1.55.0とPython 3.12／Streamlit 1.63.0の組み合わせで実行します。各ジョブでテストとwheelの作成を行い、同じStreamlitの版を使った隔離環境へのインストールも確認します。開発用ソースでは、開発用のIntegrated Visualizerと地震情報ページを含む13ページを追跡します。wheelにはサポート対象の11ページと別途診断ツールを含み、ページ90・91とローカル診断用ページ99は含めません。ローカルのキャッシュは配布対象ではありません。

現在のworkflowは、すべてのpushとpull requestでこの全体確認を実行し、手動でも開始できます。wheelは作成しますが、ソース配布物は作成しません。使用するActionsの版と具体的な手順は `.github/workflows/ci.yml` に定義されています。全体テストの実行頻度の変更やソース配布物の確認追加は、別途方針を決める課題です。

CIでは全テストをpytest-xdistの2ワーカーで並列実行します。手元で再現するには `requirements-dev.txt` をインストールし、`python -m pytest -q -n 2 --durations=20 test` を実行します。直列で比較する場合は `python -m pytest -q -n 0 --durations=20 test` を使います。CIを手動開始する際も `workers` に `0` を選ぶと直列になり、pushとpull requestでは `2` が使われます。どちらの場合もwheelの確認は行います。並列実行の評価では、失敗や警告、テスト時間を確認してください。結果や所要時間は環境によって変わることがあります。

## テストファイル

| `test/` 内のファイル | 主な確認内容 |
| --- | --- |
| `test_basic.py` | 読み込みとバージョン情報 |
| `test_coordinate_filter_ranges.py` | 無効な座標、共通フィルター、図・地図・CSV |
| `test_custom_japanese_labels.py` | 日本語の独自列名、図のレイアウトとPNG出力 |
| `test_data_integrity.py` | 同梱データの読み込み、列、品質と大まかな値の範囲 |
| `test_depth_profile_grouping.py` | 観測のグループ化、識別子、プロファイルの境界 |
| `test_env_check_diagnostic.py` | 環境診断の依存関係、日本語フォント、直接起動 |
| `test_envgeo_assets.py` | 同梱資産と参照画像の解決 |
| `test_envgeo_user_data.py` | アップロード点の共通地図表示とホバー情報 |
| `test_envgeo_utils.py` | 共通フィルター、品質、統計、地図など |
| `test_interactive_2d3d_upload_views.py` | Interactive 2D・3Dのアップロード、図・地点地図・CSV |
| `test_interactive_2d_plot_validity.py` | 2D図の描画条件、色の欠損、選択とCSV |
| `test_integrated_session_isolation.py` | Integratedのアーカイブ表示で共有読み込み関数が置き換わらないことを架空データと同時処理で確認 |
| `test_mapping_publication.py` | 静的地図・地点地図、コンター、無効値とCSV |
| `test_matplotlib_concurrency.py` | 共通ロック下で独立したMatplotlib図とPNGを同時に作る確認 |
| `test_natural_earth_land.py` | 同梱Natural Earth陸域データとマスク |
| `test_nonfinite_page_inputs.py` | 代表的な図・地図の無限大入力 |
| `test_offline_map.py` | オフライン地図と共通地図設定 |
| `test_p03_ts_density_contour.py` | Interactive 2DのT–S密度等値線のソース確認 |
| `test_packaging_proof.py` | 配布設定、起動コマンド、内部ファイルの除外 |
| `test_public_surface.py` | 公開ページ、文書、ソース構成 |
| `test_quick_visualizer.py` | Quick Visualizerの設定、図、データの扱い |
| `test_repository_health.py` | Python構文、構成、リンク、共通ワークフロー |
| `test_salinity_plot_map_csv.py` | Salinity–δ¹⁸Oの図・地点地図・CSV |
| `test_self_contained_html.py` | 保存HTML、表示設定、ファイル名 |
| `test_ts_density_contour.py` | T–Sページの密度計算と等値線のソース確認 |
| `test_uploaded_page_overlays.py` | 専用ファイル以外の、複数ページのアップロード・描画・地図・CSV・近似 |
| `test_custom_plot_concat.py` | Custom図の列結合、値と行順 |
| `test_figure_title_space.py` | 軸枠の寸法、タイトル余白と長いタイトル |
| `test_reverse_color_pages.py` | 図・地点地図のカラーマップ反転 |
| `test_upload_sheet_selection.py` | Excelシート選択、CSV形式の警告、アップロード解除 |
| `test_uploaded_d_excess.py` | アップロード値と再計算d-excess、CSV再読み込み |
| `test_vertical_section_visualizer.py` | 測線、補間、海底、表示とCSV |

## 結果の読み方

テストには、共通関数の確認、ソースコードの記述確認、Streamlitの `AppTest` によるページ実行が含まれます。生成した図やCSVの内容をアプリ内で確認するテストもありますが、実際のブラウザでファイルを保存する操作とは異なります。また、ソースの文字列を確認するテストだけでは、機能の動作を十分に保証できません。

必要な環境や資産がない場合にスキップするテストがあります。成功件数だけでなく、スキップと警告も確認してください。Cartopy・Shapelyの処理では警告が出ることがあります。新しい警告や件数の変化は原因と影響を確認します。

ブラウザ操作、Box／Lasso、実際に保存したファイル、見た目、オンライン地図、代表的な科学的条件、大規模データでの速度は引き続き手動確認が必要です。公開する確認結果には架空データを使い、未公表データに結び付く情報や内部用記録を含めないでください。

同時処理テストは共通処理と制御した架空のセッション間動作を確認するもので、異なる架空アップロードを使う複数セッションのサーバーテストに代わるものではなく、対応可能な利用者数を保証するものでもありません。

## 今後の整備

設定や計算方法の変更に応じて代表的なテストを維持し、確認内容を保ちながらページ起動の重複を減らします。ソース記述に依存するテストは、実際の動作を確認できるか検討します。現在のバージョンを確認するテストは1.3.6を期待しており、意図的に版を変更する際に合わせて更新します。
