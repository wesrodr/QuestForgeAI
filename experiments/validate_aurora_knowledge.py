"""Conservatively screen Aurora scenario prompts into an isolated KB candidate.

Only source `system` setup text is considered for candidate premises. Dialogue
claims are retained for audit and never inserted into candidate runtime frames.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT=ROOT/"dataset/processed/aurora_roleplay_ptbr"
from backend.hybrid.predefined_contexts import CONTEXT_BY_ID
from backend.hybrid.semantic_planner import extract_description_facts
from experiments.aurora_roleplay_pipeline import classify

DOMAIN_BY_THEME={"Fantasia":"quest_fantasy","Medieval":"quest_medieval","Ficção científica":"quest_science_fiction","Futurista":"quest_futurist"}
ACTION=re.compile(r"\b(?:ameaça|atac|destr|invad|desaparec|sumiu|falh|perd|encontr|descobr|disput|roub|se rebel|control|precisa|busca|procur|surge|aparec|tent|enfrent|confront|isol|bloque|corromp|captur|resgat|negoci|prote|guarda|esconde|foge|fugiu|entreg|transport|revel|romp|abriu|aberta|fech|contamin|cerc|perseg)\w*\b",re.I)

def main():
    candidates=[json.loads(line) for line in (OUT/"context_expansion_candidates.jsonl").open(encoding="utf-8") if line.strip()]
    official=json.loads((ROOT/"backend/hybrid/world_knowledge.json").read_text(encoding="utf-8"))
    result=json.loads((OUT/"candidate_knowledge.json").read_text(encoding="utf-8"))
    result["domains"]=[dict(d,story_frames=list(d.get("story_frames",[]))) for d in official["domains"]]
    domain_map={d["id"]:d for d in result["domains"]}
    decisions=[]; frame_counts=Counter(); accepted_ids=defaultdict(list)
    for row in candidates:
        context=CONTEXT_BY_ID.get(row["context_id"])
        setup=row.get("source_setup","").strip()
        identified,scores=classify(setup)
        facts=extract_description_facts(setup)
        overlap=row.get("anchor_overlap_score",0)
        action=bool(ACTION.search(setup))
        fold=lambda s:"".join(c for c in unicodedata.normalize("NFD",s.casefold()) if unicodedata.category(c)!="Mn")
        source_words=set(re.findall(r"[a-z0-9]{4,}",fold(setup)))
        source_roots={w[:-1] if w.endswith("s") and len(w)>5 else w for w in source_words}
        anchors=set(re.findall(r"[a-z0-9]{4,}",fold(context[1]["subject"]+" "+context[1]["object"])))
        anchors-={"equipe","grupo","pessoas","responsaveis","local","regiao","situacao","recursos","informacoes","controle","acesso","direito","direitos"}
        anchor_roots={w[:-1] if w.endswith("s") and len(w)>5 else w for w in anchors}
        context_anchor_match=bool(source_roots&anchor_roots)
        sentences=[re.sub(r"^Contexto:\s*","",s.strip(),flags=re.I) for s in re.split(r"(?<=[.!?])\s+|\n+",setup) if len(s.strip())>=25]
        if not setup or len(setup)<80:
            status,reason="rejected","premissa de cenário ausente ou curta demais para sustentar um acontecimento"
        elif identified and identified!=row["theme"]:
            status,reason="rejected",f"classificação local da premissa diverge do tema atribuído ({identified})"
        elif not context_anchor_match:
            status,reason="rejected","a premissa fonte não menciona entidade nem objeto distintivo do contexto-alvo"
        elif overlap<2:
            status,reason="revisão humana","ligação lexical fraca com o contexto oficial; associação temática incerta"
        elif identified is None:
            status,reason="revisão humana","o tema da premissa é ambíguo pelo léxico local"
        elif not action:
            status,reason="revisão humana","não foi identificado acontecimento explícito com regra local conservadora"
        elif len(sentences)<2:
            status,reason="revisão humana","a premissa não oferece dois segmentos completos para separar acontecimento e conflito"
        elif len(setup)>1800:
            status,reason="revisão humana","premissa extensa; requer seleção e revisão manual do trecho relevante"
        else:
            status,reason="aceita para experimento","premissa explícita no campo system, tema concordante e ligação lexical forte; fala de personagem não utilizada"
        item={"context_id":row["context_id"],"theme":row["theme"],"record_id":row["record_id"],"source_file":row["provenance"]["source_file"],"source_line":row["provenance"]["line"],"source_setup_sha256":hashlib.sha256(setup.encode("utf-8")).hexdigest(),"anchor_overlap_score":overlap,"context_anchor_match":context_anchor_match,"setup_theme":identified,"theme_scores":scores,"extracted_event_kind":facts.get("event_kind"),"extracted_subject":facts.get("subject"),"extracted_object":facts.get("object"),"status":status,"reason":reason,"used_dialogue_claims":False}
        if status=="aceita para experimento":
            # Keep the source excerpt verbatim and small. Generic mission scaffold
            # is explicitly marked as QuestForge composition, not Aurora knowledge.
            premise_parts=[]
            for sentence in sentences[:2]:
                if len(" ".join(premise_parts+[sentence]))>700: break
                premise_parts.append(sentence)
            if len(premise_parts)<2:
                # This condition is also screened above; retain a defensive guard.
                item["status"]="revisão humana"; item["reason"]="não há dois segmentos completos com até 700 caracteres"
                decisions.append(item); continue
            premise=" ".join(premise_parts)
            ctx_entry=context[1]
            frame_id=f"aurora_{row['context_id']}_{row['record_id']}"
            frame={"id":frame_id,"role":ctx_entry["subject"],"place":ctx_entry["place"],"event":premise_parts[0],"conflict":premise_parts[1],"entity":ctx_entry["object"],"motivation":"responder ao acontecimento descrito na premissa e registrar uma condição verificável","consequence":"a situação descrita permanecer sem uma resposta verificada","obstacle":"As condições descritas na premissa podem alterar o percurso; a equipe deve confirmar a rota antes de agir.","reward":"O resultado verificado fica registrado para as pessoas envolvidas.","source":{"dataset":"Aurora Roleplay PT-BR","source_file":item["source_file"],"line":item["source_line"],"record_id":item["record_id"],"field":"system setup_context","sha256":item["source_setup_sha256"],"status":"synthetic_prompt_premise_experimental","dialogue_claims_used":False},"predefined_context_id":row["context_id"],"features":["aurora_experimental"]}
            domain_map[DOMAIN_BY_THEME[row["theme"]]]["story_frames"].append(frame)
            item["candidate_frame_id"]=frame_id; accepted_ids[row["context_id"]].append(frame_id); frame_counts[row["theme"]]+=1
        decisions.append(item)
    (OUT/"suggestion_decisions.jsonl").write_text("".join(json.dumps(x,ensure_ascii=False)+"\n" for x in decisions),encoding="utf-8")
    (OUT/"candidate_runtime_knowledge.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    statuses=Counter(d["status"] for d in decisions)
    summary={"suggestions_reviewed":len(decisions),"decisions":dict(statuses),"accepted_experimental_frames_by_theme":dict(frame_counts),"contexts_with_accepted_frames":len(accepted_ids),"accepted_frames_by_context":{k:len(v) for k,v in accepted_ids.items()},"verified_dialogue_facts":0,"validated_causal_relations":0,"provenance_preserved":True,"dialogue_claims_added_to_runtime":False,"generic_scaffold_is_original_questforge_composition":True,"production_knowledge_changed":False}
    (OUT/"knowledge_validation_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=="__main__": main()
