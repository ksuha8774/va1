"""schema.py → фраза/категория для BERT либо пары фраза/описание для Cross-Encoder."""
import argparse
import ast
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def phrase_groups(sources, frames):
    """Read explicitly related variants from the same snapshot as the frames."""
    content = sources.get("classification_groups.py")
    if content is None:
        return {}
    try:
        node, = ast.parse(content, "classification_groups.py").body
        if (not isinstance(node, ast.Assign) or len(node.targets) != 1
                or not isinstance(node.targets[0], ast.Name)
                or node.targets[0].id != "CLASSIFICATION_GROUPS"):
            raise ValueError
        groups = ast.literal_eval(node.value)
    except (SyntaxError, ValueError, TypeError) as exc:
        raise ValueError("classification_groups.py должен объявлять словарь CLASSIFICATION_GROUPS") from exc
    if not isinstance(groups, dict):
        raise ValueError("CLASSIFICATION_GROUPS должен быть словарём")
    known = {text.strip() for frame in frames for text in frame.category.phrases}
    assigned = {}
    for group, texts in groups.items():
        if (not isinstance(group, str) or not group.strip() or not isinstance(texts, (list, tuple))
                or len(texts) < 2):
            raise ValueError("В группе классификации нужны имя и хотя бы две фразы")
        for text in texts:
            if not isinstance(text, str) or text not in known or text in assigned:
                raise ValueError(f"Фраза группы отсутствует в схеме или назначена дважды: {text!r}")
            assigned[text] = "template/" + group
    return assigned


def generate(kind, output_dir, schema_path=None, *, examples_path=None, examples_mode=None, holdouts=()):
    from application.prepare_classification import PrepareFrameClassificationUseCase
    from infrastructure.domain_profiles import DomainRegistry
    from infrastructure.schema_repository import InMemorySchemaRepository
    from infrastructure.schema_source import extra_model_sources, model_source_hash, read_model_sources, read_schema
    from infrastructure.bio_provenance import classification_fingerprint
    from tools.data_generation.infrastructure.json_cross_encoder_repository import JsonCrossEncoderRepository

    source=Path(schema_path) if schema_path is not None else DomainRegistry(ROOT).get().schema
    sources = read_model_sources(source)
    frames, _ = read_schema(source, sources=sources)
    groups = phrase_groups(sources, frames)
    audit = None
    if examples_path is not None:
        from application.additional_examples import load_examples, prepare_examples
        from scripts.generate_gliner_data import _holdouts
        examples, digest = load_examples(examples_path)
        keys, test_inputs = _holdouts(holdouts)
        frames, audit = prepare_examples(frames, examples, examples_mode, keys)
        audit.update(input_sha256=digest, holdouts=test_inputs)
    records=PrepareFrameClassificationUseCase(InMemorySchemaRepository(frames)).execute(kind, phrase_groups=groups)
    if read_model_sources(source) != sources:
        raise ValueError("Схема или словарь изменились во время разметки. Повторите запуск.")
    source_hash = model_source_hash(sources)
    output=Path(output_dir)
    output.mkdir(parents=True,exist_ok=False)
    filename='dataset_classifier.json' if kind=='classifier' else 'cross_encoder_dataset.json'
    if kind=='cross_encoder':
        JsonCrossEncoderRepository(str(output/filename)).save(records)
    else:
        (output/filename).write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
    positives=[row for row in records if row.get('label',1)==1]
    summary={'kind':kind,'source':str(source.resolve().relative_to(ROOT)) if source.resolve().is_relative_to(ROOT) else source.name,'source_kind':'python_schema',
             'frames':len(frames),'phrases':len(positives),'records':len(records),
             'dictionary_checked':len(records),'needs_review':0,
             'categories':dict(Counter(row.get('class',row.get('category')) for row in positives)),
             'input_sha256':source_hash,
             'schema_sha256':source_hash,
             'pipeline_sha256':classification_fingerprint(),
             'training_started':False,'train_test_split':False,
             'filename':filename}
    if kind=='cross_encoder':
        summary.update(positives=len(positives),negatives=len(records)-len(positives),pair_order=['query','candidate'])
    if extra := extra_model_sources(sources):
        summary["model_source_files"] = extra
    if audit is not None:
        from application.additional_examples import save_audit
        save_audit(output, audit)
        summary["additional_examples"] = {"mode": audit["mode"], "input_sha256": audit["input_sha256"],
                                          "accepted": len(audit["accepted"]), "rejected": len(audit["rejected"])}
    (output/'manifest.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    for name, content in sources.items():
        (output / name).write_bytes(content)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kind',required=True,choices=['classifier','cross_encoder'])
    parser.add_argument('--schema',type=Path)
    parser.add_argument('--output',type=Path,default=ROOT/'runs/schema_classification'/datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S'))
    parser.add_argument('--additional-examples',type=Path,help=argparse.SUPPRESS)
    parser.add_argument('--examples-mode',choices=['additional_only','combined'],help=argparse.SUPPRESS)
    parser.add_argument('--holdout',type=Path,action='append',default=[],help=argparse.SUPPRESS)
    args=parser.parse_args()
    try:
        print(json.dumps(generate(args.kind,args.output,args.schema,examples_path=args.additional_examples,
                                  examples_mode=args.examples_mode,holdouts=args.holdout),ensure_ascii=False,indent=2))
    except (ValueError,OSError) as exc:
        print(f'Ошибка: {exc}',file=sys.stderr)
        return 1
    return 0


if __name__=='__main__':
    raise SystemExit(main())
