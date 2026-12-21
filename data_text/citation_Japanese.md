# EnvGeo-Seawaterの引用方法

## ソフトウェアを引用する

アーカイブ済みの安定版v1.3.5を使用した場合は、次のように引用してください。

> Ishimura, T. (2026). *EnvGeo-Seawater: An Interactive Platform for
> Exploring Seawater Isotope and Hydrographic Data* (Version 1.3.5).
> Zenodo. https://doi.org/10.5281/zenodo.23428743

上記は固定版v1.3.5のZenodo DOIです。全版共通のconcept DOIは
<https://doi.org/10.5281/zenodo.23117783>です。実際に使用した版に
固定版DOIがある場合は、その版のDOIを引用してください。

バージョン1.3.6は、v1.3.5のDOIではアーカイブされていません。1.3.6の固定版DOIは未確定です。
論文などには、適切であればアーカイブ済みの安定版の使用を推奨します。
リリース候補や開発版を使用する場合は、全版共通のconcept DOIに加えてリポジトリURLと
正確なコミットを記録し、未コミットの変更があれば別途保存・公開するなどして
使用した状態を特定できるようにしてください。concept DOIだけでは、特定の
開発時点の状態を識別・保存できません。

## 原典データを引用する

EnvGeo-Seawaterは、引用情報を伴うデータセットを統合して表示・解析する
プラットフォームです。ソフトウェアの引用に加えて、**解析、図、表の作成に
使用した各データセットの原典提供者**も引用してください。

1. **Data Sources**タブで、使用したデータセットを確認します。
2. 対応する原著論文、データベース記録、またはDOIを、方法・図キャプション・
   学会発表スライド・データ利用の記載に引用します。
3. 使用したデータセット、適用したフィルター、ソフトウェア版を明記し、解析内容を
   読者が把握・再現できるようにします。

Data Sourcesタブには、日本周辺縁海の中核コレクションのほか、NASA GISSや
PAGES CoralHydro2kを含む外部参照データセットの出典を掲載しています。結果、図、表、
学会発表に実際に用いたデータセットだけを引用してください。

機械可読なソフトウェア引用情報は
[CITATION.cff](https://github.com/envgeo/seawater_map/blob/main/CITATION.cff)でも提供しています。
