# 提取列，修改列名
python select_data.py
# 去掉引号
cat data.csv |sed '1c\id,gene,species,transcript,pro_seqs,ter_seqs,median,gene_family,div1' |sed 's/"//g' > data3.csv

