import pandas as pd

# 读取原始数据，保留第一行作为表头，禁止自动转换 'NA' 等其他缺省值
df = pd.read_csv('data.csv', dtype=str, keep_default_na=False)

# 1. 根据规则重命名列（原列名 -> 新列名）
rename_dict = {
    df.columns[0]: 'id',          # 第一列原为空字符串，改为 'id'
    'promoter': 'pro_seqs',
    'terminator': 'ter_seqs',
    'median_TPM': 'median',
    'group_for_cross_validation': 'div1'
}
# gene, species, transcript, gene_family 保持不变，不需修改
df.rename(columns=rename_dict, inplace=True)

# 2. 为了按 div1 数值抽样，生成辅助列（保留原字符串列不变）
df['div1_num'] = pd.to_numeric(df['div1'], errors='coerce').astype('Int64')  # 允许缺失值
valid_df = df.dropna(subset=['div1_num'])

if len(valid_df) < len(df):
    print(f"警告：{len(df) - len(valid_df)} 行的 div1 列不是有效数字，已跳过。")

# 3. 按物种分组，对每个 div1 值（1~5）各抽取 200 行
def sample_by_species(species_df):
    frames = []
    species_name = species_df['species'].iloc[0]
    for div_value in [1, 2, 3, 4, 5]:
        group = species_df[species_df['div1_num'] == div_value]
        n_available = len(group)
        n_sample = min(200, n_available)
        if n_sample < 200:
            print(f"警告：物种 {species_name} 的 div1={div_value} 仅有 {n_available} 行，将全部抽取。")
        sampled = group.sample(n=n_sample, random_state=42)
        frames.append(sampled)
    return pd.concat(frames)

result = valid_df.groupby('species', group_keys=False).apply(sample_by_species)

# 4. 删除辅助列，恢复原始的 div1 列（字符串形式）
result.drop(columns=['div1_num'], inplace=True)

# 5. 保存结果
result.to_csv('data4.csv', index=False)
print("完成：data4.csv 已生成。")
