"""Reuse individually verified completed inputs in a new preparation identity.

An interrupted dataset need not have a whole-dataset seal. Every imported
sample must have its own original complete receipt and an unchanged recipe.
The original adapter identity is retained; conversion is never reattributed.
"""
from pathlib import Path

from .common import Invalid, canonical, digest, file_hash, inside, load_json, tree_manifest
from .data_io import Source


def validate_reuse(plan, recipes, settings):
    if plan is None:
        return None
    if (not isinstance(plan, dict)
            or set(plan) != {'schema', 'dataset', 'preparation_sha256', 'receipts'}
            or plan['schema'] != 'avb.dataset-reuse.v1' or not isinstance(plan['receipts'], dict)
            or not plan['receipts']):
        raise Invalid('Explicit complete-sample reuse bindings are required')
    root = Path(plan['dataset'])
    if not root.is_absolute() or any(p.is_symlink() for p in [root, *root.parents]):
        raise Invalid('Reuse requires an original absolute dataset directory')
    original = load_json(root/'preparation-lock.json')
    if digest(original) != plan['preparation_sha256'] or original['settings'] != settings:
        raise Invalid('Original dataset preparation or scoring settings changed')
    old = {r['id']: r for r in original['plan']['samples']}
    current = {r['id']: r for r in recipes}
    for name, expected in plan['receipts'].items():
        if name not in current or name not in old or current[name] != old[name]:
            raise Invalid('A changed sample recipe cannot reuse its previous conversion')
        path = inside(root, 'private/'+name+'.receipt.json')
        if file_hash(path) != expected:
            raise Invalid('Original complete-sample receipt changed')
        receipt = load_json(path)
        if (receipt['preparation_sha256'] != digest(original)
                or receipt['recipe_sha256'] != digest(current[name])):
            raise Invalid('Original complete sample does not belong to its recorded preparation')
    return root, original


def import_completed_sample(reuse, validated, recipe, source_root, writer, identity):
    if validated is None or recipe['id'] not in reuse['receipts']:
        return False
    root, original = validated
    name = recipe['id']
    path = root/'private'/(name+'.receipt.json')
    if file_hash(path) != reuse['receipts'][name]:
        raise Invalid('Original complete-sample receipt changed during import')
    receipt = load_json(path)
    for relative, expected in receipt['source_files'].items():
        if file_hash(inside(source_root, relative)) != expected:
            raise Invalid('Original raw data changed before completed-sample reuse')
    inventory = Source(source_root)
    for directory, record in receipt['source_directories'].items():
        if inventory.directory(directory, set(record['suffixes'])) != record['files']:
            raise Invalid('Original raw inventory changed before completed-sample reuse')
    for prefix, field in [('public', 'public_files'), ('private', 'private_files')]:
        directory = root/prefix/name
        if tree_manifest(directory) != receipt[field]:
            raise Invalid('Original completed sample artifacts changed')
        for relative, expected in receipt[field].items():
            source = inside(directory, relative)
            destination = writer.bytes(prefix+'/'+name+'/'+relative, source.read_bytes())
            if file_hash(destination) != expected['sha256']:
                raise Invalid('Completed-sample copy did not preserve its original bytes')
    writer.bytes('reuse/preparation-lock.json', (canonical(original)+'\n').encode())
    writer.bytes('reuse/'+name+'.receipt.json', path.read_bytes())
    reused = {**receipt, 'preparation_sha256': digest(identity),
              'reused_original': {'preparation_sha256': digest(original),
                  'receipt_sha256': reuse['receipts'][name],
                  'adapter': original['adapter'], 'conversion_reexecuted': False}}
    writer.bytes('private/'+name+'.receipt.json', (canonical(reused)+'\n').encode())
    return True
