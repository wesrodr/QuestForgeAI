"""Seeded, intent-conditioned composition of independent narrative components.

This is an opt-in experiment. Templates are clauses and causal paths, not
complete missions; the selected setting, event and target remain source facts.
"""
from __future__ import annotations

from copy import deepcopy
import re
import unicodedata

from backend.hybrid.constraints import NarrativePlan


def _fold(text: str) -> str:
    value=unicodedata.normalize("NFD",text.casefold())
    return "".join(c for c in value if unicodedata.category(c)!="Mn")


_STRATEGIES={
 "investigar": (
  ("confrontar_registros", "Confrontar registros sobre {target}, reconstruir a sequência e registrar a evidência que sustenta a conclusão.", "a sequência sobre {target} for reconstruída com evidências registradas", ("preservar_registros","comparar_versoes","verificar_sequencia")),
  ("rastrear_indicios", "Rastrear indícios ligados a {target}, comparar suas origens e documentar a causa mais bem sustentada.", "a origem de {target} for sustentada por indícios comparados e documentados", ("rastrear_indicios","testar_origem","registrar_conclusao")),
  ("verificar_testemunhos", "Verificar relatos sobre {target}, resolver divergências com dados disponíveis e registrar o que pôde ser confirmado.", "os relatos sobre {target} forem confrontados com dados e as conclusões registradas", ("reunir_relatos","confrontar_evidencias","confirmar_achado")),
 ),
 "localizar": (
  ("triangular_pistas", "Cruzar pistas sobre {target}, eliminar incompatibilidades e confirmar a posição encontrada.", "a posição de {target} for confirmada por pistas compatíveis", ("reunir_pistas","triangular_posicao","confirmar_local")),
  ("seguir_rastro", "Seguir o rastro de {target}, verificar cada referência e comunicar sua localização confirmada.", "o rastro de {target} levar a uma posição verificada e comunicada", ("identificar_rastro","verificar_referencias","comunicar_posicao")),
  ("comparar_rotas", "Comparar rotas associadas a {target}, confirmar o ponto de referência e registrar onde foi encontrado.", "a rota até {target} e o ponto de localização forem registrados", ("comparar_rotas","checar_referencia","registrar_local")),
 ),
 "recuperar": (
  ("retirada_segura", "Alcançar {target}, avaliar as condições de retirada e registrar sua entrega segura.", "{target} for retirado e entregue em segurança com recebimento registrado", ("avaliar_acesso","retirar_recurso","confirmar_entrega")),
  ("cadeia_custodia", "Localizar {target}, preservar sua integridade e documentar a transferência às pessoas responsáveis.", "a integridade de {target} e a transferência responsável forem documentadas", ("localizar_recurso","preservar_integridade","registrar_transferencia")),
  ("recuperacao_por_etapas", "Planejar a recuperação de {target} por etapas, verificar cada condição e confirmar o recebimento.", "as etapas de recuperação de {target} forem verificadas até o recebimento", ("planejar_retirada","executar_etapas","confirmar_recebimento")),
 ),
 "proteger": (
  ("reducao_exposicao", "Reduzir a exposição de {target}, estabelecer uma zona segura e confirmar que o risco imediato cessou.", "{target} permanecer em segurança e o risco imediato deixar de alcançar a zona protegida", ("reduzir_exposicao","estabelecer_zona","verificar_seguranca")),
  ("defesa_em_camadas", "Proteger {target} em etapas, manter uma alternativa de retirada e verificar a segurança ao final.", "{target} permanecer protegido com uma retirada disponível até a verificação final", ("organizar_defesa","manter_retirada","verificar_protecao")),
  ("protecao_coordenada", "Coordenar a proteção de {target}, distribuir responsabilidades e confirmar a cobertura dos pontos vulneráveis.", "as responsabilidades e a cobertura de {target} forem confirmadas", ("distribuir_papeis","cobrir_pontos","confirmar_cobertura")),
 ),
 "transportar": (
  ("rota_segmentada", "Conduzir {target} por trechos verificados, manter contato entre as equipes e confirmar a chegada.", "{target} chegar ao destino após a verificação dos trechos e a confirmação de contato", ("verificar_trecho","manter_contato","confirmar_chegada")),
  ("rota_alternativa", "Levar {target} ao destino por uma rota confirmada, mantendo uma alternativa para cada bloqueio encontrado.", "{target} chegar ao destino por rota confirmada com alternativa registrada", ("confirmar_rota","contornar_bloqueio","registrar_chegada")),
  ("custodia_de_transporte", "Transportar {target} com pontos de transferência definidos e registrar cada entrega até o destino.", "cada transferência de {target} e a chegada ao destino forem registradas", ("definir_transferencias","acompanhar_transporte","confirmar_destino")),
 ),
 "reparar": (
  ("isolar_e_testar", "Isolar a falha ligada a {target}, reparar a causa confirmada e testar a estabilidade do sistema.", "a causa da falha em {target} for corrigida e o sistema passar pelo teste de estabilidade", ("isolar_falha","corrigir_causa","testar_estabilidade")),
  ("restauracao_controlada", "Restaurar {target} em etapas verificáveis e interromper a intervenção se outra falha surgir.", "{target} voltar a operar após etapas de restauração verificadas", ("diagnosticar_sistema","restaurar_etapa","verificar_operacao")),
  ("reparo_com_contingencia", "Reparar {target}, manter uma condição de contingência e confirmar seu funcionamento sob carga.", "{target} funcionar sob teste e a contingência permanecer disponível até a confirmação", ("preparar_contingencia","reparar_sistema","testar_sob_carga")),
 ),
 "negociar": (
  ("termos_verificaveis", "Ouvir as partes sobre {target}, formular termos verificáveis e registrar a aceitação de cada representante.", "as partes aceitarem e registrarem termos verificáveis sobre {target}", ("ouvir_partes","formular_termos","registrar_aceitacao")),
  ("troca_de_concessoes", "Identificar limites das partes sobre {target}, propor concessões compatíveis e documentar o acordo aceito.", "as concessões sobre {target} forem aceitas e documentadas por todas as partes", ("mapear_limites","propor_concessoes","documentar_acordo")),
  ("mediacao_escalonada", "Organizar uma mediação sobre {target}, resolver primeiro os pontos comuns e submeter os termos restantes à decisão conjunta.", "os pontos comuns e os termos restantes sobre {target} forem decididos e registrados", ("estabelecer_pontos_comuns","mediar_pendencias","registrar_decisao")),
 ),
 "impedir": (
  ("interromper_causa", "Identificar a etapa que mantém {target} em curso, interrompê-la e verificar que o efeito previsto não ocorreu.", "a etapa que mantém {target} em curso for interrompida antes do efeito previsto", ("localizar_etapa","interromper_acao","verificar_efeito")),
  ("conter_propagacao", "Conter {target}, limitar sua propagação e verificar se as pessoas ou locais afetados deixaram de estar expostos.", "{target} deixar de se propagar e a exposição relacionada ser verificada como encerrada", ("conter_fonte","limitar_propagacao","verificar_exposicao")),
  ("prevenir_recorrencia", "Bloquear a condição que permite {target}, manter uma salvaguarda e testar se a ameaça pode voltar a ocorrer.", "a condição para {target} for bloqueada e a salvaguarda passar por teste", ("identificar_condicao","ativar_salvaguarda","testar_recorrencia")),
 ),
 "explorar": (
  ("mapear_por_segmentos", "Mapear {target} por segmentos, identificar referências seguras e registrar uma rota de retorno.", "{target} for mapeado por segmentos com referências e rota de retorno registradas", ("inspecionar_segmento","registrar_referencia","verificar_retorno")),
  ("comparar_percursos", "Comparar percursos até {target}, verificar as condições encontradas e registrar a rota compatível com as restrições.", "os percursos até {target} forem comparados e uma rota compatível for verificada", ("levantar_percursos","verificar_condicoes","selecionar_rota")),
  ("exploracao_reversivel", "Avançar até {target} em etapas reversíveis, documentar mudanças observadas e manter uma rota segura de retorno.", "{target} for alcançado com observações documentadas e retorno seguro confirmado", ("definir_limite_seguro","avancar_reversivelmente","confirmar_retorno")),
 ),
 "criar": (
  ("plano_em_etapas", "Definir etapas para {target}, atribuir responsabilidades e obter a aprovação dos envolvidos.", "as etapas e responsabilidades para {target} forem aprovadas e registradas", ("definir_etapas","atribuir_responsaveis","obter_aprovacao")),
  ("alternativas_comparadas", "Elaborar alternativas para {target}, comparar seus efeitos e selecionar uma proposta aceita pelas partes.", "as alternativas para {target} forem comparadas e uma proposta for aceita", ("elaborar_alternativas","comparar_efeitos","selecionar_proposta")),
  ("implementacao_piloto", "Preparar um piloto para {target}, definir critérios de interrupção e validar o resultado com os envolvidos.", "o piloto de {target} atender aos critérios definidos e ser validado pelos envolvidos", ("definir_criterios","executar_piloto","validar_resultado")),
 ),
}

_OBSTACLES={
 "investigar": ("Os registros ligados a {target} estão incompletos e duas fontes precisam ser confrontadas.","Uma evidência sobre {target} pode ter sido alterada antes de ser preservada.","As versões sobre {target} divergem e a sequência dos fatos ainda não foi confirmada."),
 "localizar": ("As pistas sobre {target} apontam para posições diferentes e precisam ser trianguladas.","O último sinal de {target} é incompleto e a área de busca tem acesso limitado.","As referências para {target} mudam durante a busca e exigem confirmação independente."),
 "recuperar": ("O acesso a {target} está bloqueado e a retirada pode danificar o recurso.","A condição de {target} precisa ser verificada antes de movê-lo.","A rota para retirar {target} tem um ponto de passagem ainda não confirmado."),
 "proteger": ("A exposição de {target} pode mudar enquanto a equipe organiza a proteção.","A rota de retirada de {target} ainda não foi confirmada como segura.","Os recursos disponíveis para proteger {target} precisam durar até a verificação final."),
 "transportar": ("A rota de {target} tem trechos sem confirmação e o grupo não pode se separar.","Um bloqueio pode interromper o transporte de {target} antes do ponto de transferência.","O contato entre as equipes durante o transporte de {target} pode falhar."),
 "reparar": ("A origem da falha em {target} ainda não foi isolada e uma intervenção pode afetar outras funções.","O teste de {target} pode revelar uma falha secundária antes da estabilização.","A contingência de {target} é limitada enquanto o reparo está em andamento."),
 "negociar": ("As partes divergem sobre {target} e nenhuma aceita termos sem critérios verificáveis.","Um ponto de {target} depende de informação que as partes ainda não confirmaram.","As concessões sobre {target} podem afetar responsabilidades ainda não acordadas."),
 "impedir": ("A condição que mantém {target} em curso ainda não foi identificada.","A contenção de {target} exige agir antes que o efeito seguinte se propague.","Uma salvaguarda contra {target} pode falhar se a origem não for isolada."),
 "explorar": ("O acesso a {target} ainda não foi confirmado e as condições podem mudar no percurso.","As referências para mapear {target} são incompletas e o retorno precisa permanecer seguro.","Uma rota até {target} pode ficar indisponível antes de a equipe concluir o levantamento."),
 "criar": ("Os envolvidos discordam sobre {target} e as responsabilidades ainda não estão distribuídas.","As alternativas para {target} dependem de limites que ainda precisam ser acordados.","O piloto de {target} não pode avançar sem critérios de interrupção verificáveis."),
}

_REWARDS={
 "investigar": ("O relatório de evidências sobre {target} fica registrado para consulta das partes.","As fontes confrontadas sobre {target} são preservadas junto à conclusão verificada.","A sequência confirmada sobre {target} é entregue a quem solicitou a apuração."),
 "localizar": ("A posição confirmada de {target} é comunicada às pessoas responsáveis.","O percurso e as referências para {target} ficam registrados para uma equipe de apoio.","A localização verificada de {target} permite que as partes retomem a próxima etapa."),
 "recuperar": ("O recebimento seguro de {target} é documentado para as pessoas responsáveis.","A integridade de {target} é confirmada e a transferência fica registrada.","A entrega verificada de {target} libera o recurso para o uso previsto."),
 "proteger": ("A condição segura de {target} é confirmada e a equipe recebe apoio para a etapa seguinte.","O plano de proteção de {target} fica documentado para as pessoas envolvidas.","A verificação da segurança de {target} permite retomar as atividades protegidas."),
 "transportar": ("A chegada de {target} é confirmada e o recebimento fica registrado.","Os pontos de transferência de {target} ficam documentados para futuras operações.","A entrega de {target} libera a equipe para concluir o atendimento previsto."),
 "reparar": ("O teste de estabilidade de {target} é registrado para a equipe responsável.","A operação de {target} é liberada após a verificação documentada.","A contingência de {target} permanece disponível até a confirmação final."),
 "negociar": ("Os termos aceitos sobre {target} ficam registrados e disponíveis às partes.","As responsabilidades acordadas sobre {target} são confirmadas pelos representantes.","O acordo verificado sobre {target} permite às partes iniciar a etapa aprovada."),
 "impedir": ("A interrupção de {target} é verificada e o risco correspondente pode ser encerrado.","A salvaguarda contra {target} fica documentada para as pessoas afetadas.","A verificação de que {target} foi contido permite retomar as atividades protegidas."),
 "explorar": ("O mapa verificado de {target} fica disponível às próximas equipes.","As referências e a rota de retorno de {target} são registradas para futuras expedições.","A rota confirmada até {target} permite planejar a etapa seguinte com segurança."),
 "criar": ("As etapas aprovadas para {target} ficam registradas com as responsabilidades acordadas.","A proposta verificada de {target} pode avançar com os recursos autorizados.","O piloto validado de {target} fornece critérios documentados para a continuidade."),
}

_TITLES={
 "investigar":("Evidências sobre {target}","A sequência de {target}","Apuração: {target}","Pistas sobre {target}","O que ocorreu com {target}?","Registros de {target}"),
 "localizar":("Rastro de {target}","Onde está {target}?","Coordenadas de {target}","Busca: {target}","O último sinal de {target}","Localização de {target}"),
 "recuperar":("Resgate de {target}","Retirada segura: {target}","De volta: {target}","Recuperação de {target}","Integridade de {target}","Entrega de {target}"),
 "proteger":("Zona segura: {target}","Proteção de {target}","Manter {target} a salvo","Cobertura para {target}","Risco ao redor de {target}","Segurança de {target}"),
 "transportar":("Rota para {target}","Chegada segura: {target}","Trajeto de {target}","Pontos de transferência: {target}","Conduzir {target}","Percurso protegido: {target}"),
 "reparar":("Diagnóstico de {target}","Restaurar {target}","Estabilidade de {target}","Reparo controlado: {target}","Teste de {target}","Retomar {target}"),
 "negociar":("Termos para {target}","Mediação: {target}","Acordo sobre {target}","Concessões para {target}","Decisão conjunta: {target}","Pontos em comum sobre {target}"),
 "impedir":("Conter {target}","Interromper {target}","Antes que {target} avance","Salvaguarda contra {target}","Risco em curso: {target}","Bloquear {target}"),
 "explorar":("Mapa de {target}","Rota de retorno: {target}","Percurso até {target}","Explorar {target}","Referências de {target}","Acesso a {target}"),
 "criar":("Plano para {target}","Etapas de {target}","Proposta: {target}","Alternativas para {target}","Implementação de {target}","Aprovação de {target}"),
}

_SUCCESS={
 "investigar":"a equipe registrar evidências sobre {target} e verificar a conclusão",
 "localizar":"a equipe confirmar a localização de {target} e comunicar o resultado",
 "recuperar":"a equipe registrar a retirada segura de {target} e confirmar o recebimento",
 "proteger":"a equipe confirmar a proteção de {target} e verificar o fim do risco imediato",
 "transportar":"a equipe confirmar a chegada de {target} e registrar o recebimento",
 "reparar":"a equipe concluir o reparo de {target} e verificar sua estabilidade",
 "negociar":"as partes registrarem um acordo verificável sobre {target}",
 "impedir":"a equipe interromper o risco ligado a {target} e verificar que ele não prossegue",
 "explorar":"a equipe concluir o mapeamento de {target} e registrar uma rota de retorno",
 "criar":"os envolvidos aprovarem um plano para {target} com etapas e responsabilidades registradas",
}


def compose_narrative(bundle: dict, *, intent: str, rng, context: dict | None, difficulty: str) -> tuple[dict, dict]:
    """Choose a compatible strategy, causal chain, obstacle and outcome clause."""
    bundle=dict(bundle)
    plan=bundle["plan"]; narrative=deepcopy(bundle["narrative"])
    target=plan.target.strip().rstrip(".")
    strategies=_STRATEGIES[intent]
    strategy_id,objective_tpl,success_tpl,route=rng.choice(strategies)
    title=rng.choice(_TITLES[intent]).format(target=target)
    if len(title)>72: title=title[:69].rsplit(" ",1)[0].rstrip(" ,;:")+"…"
    obstacle=rng.choice(_OBSTACLES[intent]).format(target=target)
    reward=rng.choice(_REWARDS[intent]).format(target=target)
    context_entity=(context or {}).get("object","").strip()
    if context_entity:
        entity_terms={x for x in re.findall(r"[a-z0-9]+",_fold(context_entity)) if len(x)>3}
        if entity_terms and not entity_terms.intersection(re.findall(r"[a-z0-9]+",_fold(obstacle))):
            obstacle += f" A relação com {context_entity} precisa ser verificada antes da ação."
    outcome_options=(
      f"Sem uma resposta, {target} continuaria sem confirmação e a etapa seguinte permaneceria suspensa.",
      f"Se a equipe não concluir a ação, a situação ligada a {target} continuará sem uma condição de encerramento verificável.",
      f"A falta de confirmação sobre {target} manteria as pessoas envolvidas sem base para decidir o próximo passo.",
    )
    consequence=rng.choice(outcome_options)
    objective=objective_tpl.format(target=target)
    success=_SUCCESS[intent].format(target=target)
    plan.obstacle=obstacle; plan.success=success; plan.reward=reward
    current_context=narrative.get("context","").strip().rstrip(" .")
    narrative_context=(current_context+". "+consequence) if current_context else consequence
    narrative.update({"title":title,"objective":objective,"success":success,"obstacle":obstacle,"reward":reward,"consequence":consequence,
      "context":narrative_context,
      "causal_strategy":strategy_id,"causal_route":list(route),"composition_version":"combinatorial-v1",
      "causal_structure":{"trigger":(context or {}).get("event",narrative.get("event","")),"cause":"não identificada nos dados; tratada como desconhecida","central_problem":narrative.get("event",""),"intent":intent,"strategy":strategy_id,"goal":objective,"obstacle":obstacle,"consequence":consequence,"reward_condition":success},
      "composition_components":{"setting":(context or {}).get("setting",narrative.get("context_label","")),"entity":(context or {}).get("object",target),"initial_event":(context or {}).get("event",narrative.get("event","")),"conflict":narrative.get("event",""),"target":target,"intent":intent,"strategy":strategy_id,"obstacle":obstacle,"consequence":consequence,"reward":reward}})
    bundle["narrative"]=narrative
    return bundle,{"strategy":strategy_id,"causal_route":route,"intent":intent}


def validate_combinatorial_realization(*, request: dict, plan: NarrativePlan, narrative: dict, fields: dict) -> list[str]:
    """Check explicit component links that the generic text validator cannot infer."""
    errors=[]; structure=narrative.get("causal_structure",{})
    if not structure: return ["causal_structure_missing"]
    if fields.get("TEMA")!=request.get("theme") or fields.get("TIPO")!=request.get("mission_type") or fields.get("DIFICULDADE")!=request.get("difficulty"):
        errors.append("request_parameters_changed")
    fold=_fold
    objective=fold(fields.get("OBJETIVO","")); obstacle=fold(fields.get("OBSTACULO","")); reward=fold(fields.get("RECOMPENSA","")); context=fold(fields.get("CONTEXTO","")); consequence=fold(narrative.get("consequence",""))
    target_tokens={x for x in re.findall(r"[a-z0-9]+",fold(plan.target)) if len(x)>3 and x not in {"para","sobre","entre","local","rota","origem","causa","regiao"}}
    if not target_tokens or not any(token in objective for token in target_tokens): errors.append("goal_disconnected_from_target")
    if target_tokens and not any(token in obstacle for token in target_tokens): errors.append("obstacle_disconnected_from_target")
    if target_tokens and not any(token in reward for token in target_tokens): errors.append("reward_disconnected_from_target")
    if target_tokens and not any(token in consequence for token in target_tokens): errors.append("consequence_disconnected_from_target")
    trigger_tokens={x for x in re.findall(r"[a-z0-9]+",fold(structure.get("trigger",""))) if len(x)>4}
    context_tokens=set(re.findall(r"[a-z0-9]+",context))
    if trigger_tokens and not trigger_tokens.intersection(context_tokens): errors.append("trigger_missing_from_context")
    if not structure.get("strategy") or not structure.get("reward_condition"): errors.append("causal_link_metadata_missing")
    elif target_tokens and not any(token in fold(structure["reward_condition"]) for token in target_tokens): errors.append("reward_condition_disconnected_from_goal")
    return errors
