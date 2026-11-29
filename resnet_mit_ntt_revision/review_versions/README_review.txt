著者確認用のTeX案

main_clean.tex / PDF: 採用する本文。削除案と変更表示用の太字を除去。
main_marked.tex / PDF: 既存の著者による変更表示を保持し、今回の本文追加を\textbf、削除を\soutで表示。
manuscript_changes.tex: 今回の変更だけを抜き出した貼付用断片。図・表・数式・節見出しの置換はコメントとして併記。
reviewer_response_draft.tex / PDF: 査読コメント7項目に元の順番で対応する英文回答案。
比較基準は今回のMIT/NTT・ResNet追加評価直前の著者確認稿であり、初回投稿稿との差分ではありません。
図・表は最終データで置換したものを両版に表示します。旧版の図表を重複挿入してはいません。
両版の採用本文はcanonical manuscript/main.texと一致することを機械照合しています。
科学データ、集計、校正条件、canonical原稿は変更していません。
図2・3はTorchONN-compatibleを上段(a)(b)、in-houseを下段(c)(d)に配置しています。

TeXのコンパイル（このフォルダで、通常のTeX環境から順に実行）:
pdflatex main_clean.tex
bibtex main_clean
pdflatex main_clean.tex
pdflatex main_clean.tex
変更表示版は上記のmain_cleanをmain_markedに置き換えてください。
査読回答はpdflatex reviewer_response_draft.texで生成できます（BibTeX不要）。
必要な図・表・参考文献・付属スタイルは同梱しています。
