"""
Build spike-only (nucleotide) and spike-only nonsynonymous (amino acid)
barcode sets from the Freyja usher_barcodes.feather file, collapsing
lineages with identical spike sequences down to their most recent common
ancestor (MRCA), following the same logic as collapse_barcodes() in
freyja/utils.py (andersen-lab/Freyja @ 043b616).
"""
import os
import re
import copy
import yaml
import numpy as np
import pandas as pd
from Bio import SeqIO
from Bio.Seq import Seq

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
BARCODES_FEATHER = os.path.join(DATA_DIR, 'usher_barcodes.feather')
GFF_PATH = os.path.join(DATA_DIR, 'NC_045512_Hu-1.gff')
FASTA_PATH = os.path.join(DATA_DIR, 'NC_045512_Hu-1.fasta')
LINEAGES_YML = os.path.join(DATA_DIR, 'lineages.yml')
GENE_NAME = 'S'

SNP_RE = re.compile(r'^([A-Za-z])(\d+)([A-Za-z])$')


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_barcodes():
    return pd.read_feather(BARCODES_FEATHER).set_index('index')


def parse_gff_gene(gene_name=GENE_NAME):
    with open(GFF_PATH) as f:
        for line in f:
            if line.startswith('#'):
                continue
            fields = line.rstrip('\n').split('\t')
            if len(fields) < 9 or fields[2] != 'CDS':
                continue
            attrs = dict(kv.split('=', 1) for kv in fields[8].split(';')
                         if '=' in kv)
            if attrs.get('gene') == gene_name:
                return int(fields[3]), int(fields[4]), fields[6]
    raise ValueError(f'Gene {gene_name} not found in {GFF_PATH}')


def load_reference():
    rec = next(SeqIO.parse(FASTA_PATH, 'fasta'))
    return str(rec.seq).upper()


def load_lineage_data():
    with open(LINEAGES_YML) as f:
        lineage_yml = yaml.safe_load(f)
    return {lineage['name']: lineage for lineage in lineage_yml}


# ---------------------------------------------------------------------------
# MRCA naming (ported from Freyja utils.collapse_barcodes)
# ---------------------------------------------------------------------------

def get_path_to_root(lineage, lineage_data):
    if lineage not in lineage_data:
        for lin in lineage_data:
            if lineage_data[lin]['alias'] == lineage:
                lineage = lin
                break
    if lineage not in lineage_data or 'parent' not in lineage_data[lineage]:
        return lineage + '/'
    return get_path_to_root(
        lineage_data[lineage]['parent'], lineage_data) + lineage + '/'


def compute_mrca_name(members, lineage_data, alias_count):
    """members: list/set of *real* pango lineage names being merged.
    Returns the MRCA-based group name, mutating alias_count for
    disambiguation exactly as collapse_barcodes() does."""
    members = sorted(set(members))

    pango_aliases = []
    unresolved = []
    for lin in members:
        if lin in lineage_data:
            pango_aliases.append(lineage_data[lin]['alias'])
        else:
            unresolved.append(lin)
    if unresolved:
        print(f'  [warn] lineage(s) not found in lineages.yml, treating as '
              f'their own alias: {unresolved}')
        pango_aliases.extend(unresolved)

    def is_recomb(alias):
        top = alias.split('.')[0]
        return top in lineage_data and 'recombinant_parents' in \
            lineage_data[top]

    multiple_lin_classes = len(
        set(alias.split('.')[0] for alias in pango_aliases)) > 1

    if multiple_lin_classes:
        recombs = [a for a in pango_aliases if is_recomb(a)]
        startTypes = set(a.split('.')[0] for a in pango_aliases)
        while len(recombs) > 0:
            parent_aliases = []
            for alias in recombs:
                top = alias.split('.')[0]
                if top in lineage_data and \
                        'recombinant_parents' in lineage_data[top]:
                    parents = lineage_data[top]['recombinant_parents'] \
                        .replace('*', '').split(',')
                    parent_aliases.append(
                        [lineage_data[lin]['alias'] for lin in parents
                         if lin in lineage_data])

            distinct = []
            newRecombs = []
            mergedIn = False
            for alias, pa in zip(recombs, parent_aliases):
                for aliasP in pa:
                    if aliasP.split('.')[0] in startTypes:
                        mergedIn = True
                        pango_aliases.append(aliasP)
                        if alias in pango_aliases:
                            pango_aliases.remove(alias)
                    elif is_recomb(aliasP):
                        newRecombs.append(aliasP)
                    else:
                        distinct.append(aliasP)
            if not mergedIn:
                for r in recombs:
                    if r in pango_aliases:
                        pango_aliases.remove(r)
                pango_aliases.extend(distinct + newRecombs)

            startTypes = set(a.split('.')[0] for a in pango_aliases)
            if len(startTypes) == 1:
                break
            recombs = [a for a in pango_aliases if is_recomb(a)]

    paths = [get_path_to_root(lineage, lineage_data)
             for lineage in pango_aliases]
    mrca = os.path.commonpath(paths).split('/')[-1]

    if len(mrca) == 0:
        mrca = 'Misc'
    else:
        for lineage in lineage_data:
            if lineage_data[lineage]['alias'] == mrca:
                mrca = lineage + '-like'
                break
        if not mrca.endswith('-like'):
            mrca += '-like'

    if mrca not in alias_count:
        alias_count[mrca] = 0
    else:
        alias_count[mrca] += 1
        mrca += f'({alias_count[mrca]})'

    return mrca


def collapse_identical_rows(df, lineage_data, label_to_members):
    """Collapse rows of df (index=lineage/group labels, columns=mutations)
    that are identical, naming new groups by MRCA. label_to_members maps
    each current row label to the set of *real* pango lineages it already
    represents (identity mapping on first pass)."""
    alias_count = {}
    new_label_to_members = {}
    rename_map = {}

    duplicates = df.groupby(df.columns.tolist()).apply(
        lambda x: tuple(x.index) if len(x.index) > 1 else None).dropna()

    grouped_labels = set()
    for tup in duplicates:
        grouped_labels.update(tup)
        members = set()
        for label in tup:
            members.update(label_to_members[label])
        name = compute_mrca_name(members, lineage_data, alias_count)
        new_label_to_members[name] = sorted(members)
        for label in tup:
            rename_map[label] = name

    for label in df.index:
        if label not in grouped_labels:
            new_label_to_members[label] = label_to_members[label]

    df = df.rename(index=rename_map)
    df = df[~df.index.duplicated(keep='first')]
    return df, new_label_to_members


# ---------------------------------------------------------------------------
# Amino acid translation
# ---------------------------------------------------------------------------

def translate_snp(ref_base, pos, alt_base, cds_start, cds_seq):
    offset = pos - cds_start
    codon_index = offset // 3
    pos_in_codon = offset % 3
    codon_start = codon_index * 3
    ref_codon = cds_seq[codon_start:codon_start + 3]
    alt_codon = ref_codon[:pos_in_codon] + alt_base + \
        ref_codon[pos_in_codon + 1:]
    ref_aa = str(Seq(ref_codon).translate())
    alt_aa = str(Seq(alt_codon).translate())
    aa_pos = codon_index + 1
    is_syn = ref_aa == alt_aa
    label = f'{GENE_NAME}:{ref_aa}{aa_pos}{alt_aa}'
    return label, is_syn


def main():
    print('Loading barcodes...')
    df_barcodes = load_barcodes()
    print(f'  {df_barcodes.shape[0]} lineages x {df_barcodes.shape[1]} muts')

    print('Parsing GFF for spike CDS coordinates...')
    cds_start, cds_end, strand = parse_gff_gene()
    assert strand == '+'
    print(f'  spike CDS: {cds_start}-{cds_end} ({cds_end - cds_start + 1} nt)')

    ref_seq = load_reference()
    cds_seq = ref_seq[cds_start - 1:cds_end]

    lineage_data = load_lineage_data()

    # ---- Step 1: restrict to spike-region SNPs ----
    def snp_pos(col):
        return int(SNP_RE.match(col).group(2))

    spike_cols = [c for c in df_barcodes.columns
                  if cds_start <= snp_pos(c) <= cds_end]
    df_spike = df_barcodes[spike_cols].copy()
    print(f'Spike-only nt barcode: {df_spike.shape[1]} mutations')

    # sanity check ref bases match the reference genome
    mismatches = 0
    for c in spike_cols:
        ref_base, pos, alt_base = SNP_RE.match(c).groups()
        pos = int(pos)
        if ref_seq[pos - 1] != ref_base.upper():
            mismatches += 1
    print(f'  ref-base mismatches vs FASTA: {mismatches}')

    # ---- Step 2: collapse identical spike nt profiles by MRCA ----
    print('Collapsing lineages with identical spike nucleotide barcodes...')
    identity_map = {lin: [lin] for lin in df_spike.index}
    df_spike_collapsed, groups_nt = collapse_identical_rows(
        df_spike, lineage_data, identity_map)
    print(f'  {df_spike.shape[0]} lineages -> '
          f'{df_spike_collapsed.shape[0]} spike-nt groups')

    df_spike_collapsed.reset_index(names='lineage').to_feather(
        os.path.join(DATA_DIR, 'spike_barcodes_nt.feather'))
    df_spike_collapsed.to_csv(os.path.join(DATA_DIR, 'spike_barcodes_nt.csv'))
    with open(os.path.join(DATA_DIR, 'spike_nt_collapsed_groups.yml'), 'w') \
            as f:
        yaml.dump({k: v for k, v in groups_nt.items() if len(v) > 1}, f,
                  default_flow_style=False)

    # ---- Step 3: translate remaining spike SNPs to AA, keep nonsyn only --
    print('Translating spike SNPs to amino acid changes...')
    col_label = {}
    col_is_syn = {}
    for c in df_spike_collapsed.columns:
        ref_base, pos, alt_base = SNP_RE.match(c).groups()
        label, is_syn = translate_snp(
            ref_base, int(pos), alt_base, cds_start, cds_seq)
        col_label[c] = label
        col_is_syn[c] = is_syn

    n_syn = sum(col_is_syn.values())
    print(f'  {n_syn} synonymous / {len(col_label) - n_syn} nonsynonymous '
          f'nt columns')

    nonsyn_cols = [c for c in df_spike_collapsed.columns
                   if not col_is_syn[c]]
    df_nonsyn_nt = df_spike_collapsed[nonsyn_cols]

    # group nt columns that map to the same AA substitution (logical OR)
    label_groups = {}
    for c in nonsyn_cols:
        label_groups.setdefault(col_label[c], []).append(c)

    aa_data = {}
    for label, cols in label_groups.items():
        aa_data[label] = df_nonsyn_nt[cols].max(axis=1)
    df_aa = pd.DataFrame(aa_data, index=df_spike_collapsed.index)

    # sort columns by codon position for readability
    def label_pos(label):
        return int(re.match(r'^S:[A-Z*](\d+)[A-Z*]$', label).group(1))
    df_aa = df_aa[sorted(df_aa.columns, key=label_pos)]
    print(f'AA barcode (pre second-pass collapse): {df_aa.shape[1]} '
          f'nonsynonymous substitutions, {df_aa.shape[0]} rows')

    # ---- Step 4: second-pass collapse (dropping syn diffs may merge rows) -
    print('Collapsing lineage groups with identical AA (spike) barcodes...')
    df_aa_collapsed, groups_aa = collapse_identical_rows(
        df_aa, lineage_data, groups_nt)
    print(f'  {df_aa.shape[0]} groups -> {df_aa_collapsed.shape[0]} '
          f'AA groups')

    df_aa_collapsed.reset_index(names='lineage').to_feather(
        os.path.join(DATA_DIR, 'spike_barcodes_aa.feather'))
    df_aa_collapsed.to_csv(os.path.join(DATA_DIR, 'spike_barcodes_aa.csv'))
    with open(os.path.join(DATA_DIR, 'spike_aa_collapsed_groups.yml'), 'w') \
            as f:
        yaml.dump({k: v for k, v in groups_aa.items() if len(v) > 1}, f,
                  default_flow_style=False)

    print('Done.')
    print(f'  nt barcode:  {df_spike_collapsed.shape}')
    print(f'  aa barcode:  {df_aa_collapsed.shape}')


if __name__ == '__main__':
    main()
