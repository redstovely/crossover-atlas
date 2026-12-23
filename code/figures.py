"""Regenerates every figure and table of the paper into ../figures.

Run verify.py first: the tables quote data/missions.json and data/checks.json.
Each figure lives in its own module and can also be run on its own.
"""
from concurrent.futures import ProcessPoolExecutor

JOBS = [('fig_globes', 'fig_globes'), ('fig_geometry', 'fig_geometry'), ('fig_example', 'fig_example'),
        ('fig_locus', 'fig_gamma'), ('fig_bifurcation', 'fig_bifurcation'), ('fig_caps', 'fig_conformal'),
        ('fig_caps', 'fig_polar'), ('fig_density', 'fig_density'), ('fig_design', 'fig_design'),
        ('fig_dense', 'fig_dense'), ('tables', 'table_criticals'), ('tables', 'table_example'), ('tables', 'table_missions')]


def run(job):
    module, function = job
    getattr(__import__(module), function)()
    return f'{module}.{function}'


if __name__ == '__main__':
    with ProcessPoolExecutor(max_workers=4) as pool:
        for name in pool.map(run, JOBS):
            print('done', name)
