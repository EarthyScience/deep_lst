"""Analyses of a trained run: one package per analysis, run by deep_lst/analyse.py.

Every package names its steps in STEPS (step -> SLURM profile of conf/slurm/, in the order
they run), says in step_outputs what each step leaves behind, and has one function per step in
its run module. Its settings are the section of the same name in conf/analyses/<name>.yaml.
"""
