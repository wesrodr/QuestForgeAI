"""Typed, seed-driven composition of compatible narrative components.

This remains an opt-in experiment. It stores clauses and dependency rules, never
complete missions; event and entity facts come from the selected context/frame.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import random
import re
import unicodedata

from backend.hybrid.constraints import NarrativePlan
from backend.hybrid.neural_model import allowed_intents_for_type
from backend.hybrid.semantic_planner import _noun_phrase


def _fold(text: str) -> str:
    value = unicodedata.normalize("NFD", str(text).casefold())
    return "".join(char for char in value if unicodedata.category(char) != "Mn")


def _clean_phrase(value: str) -> str:
    """Return a stable noun phrase without nested semantic wrappers."""
    value = re.sub(r"\s+", " ", str(value or "")).strip(" .,:;")
    # Remove only duplicate type wrappers, not arbitrary repeated words.
    patterns = (
        (r"^(?:um|uma) plano para (?:um|uma) plano para ", ""),
        (r"^(?:um|uma) acordo sobre (?:um|uma) acordo sobre ", ""),
        (r"^(?:a|o) causa de (?:a|o) causa de ", ""),
        (r"^(?:as|os) circunstâncias de (?:as|os) circunstâncias de ", ""),
    )
    for pattern, replacement in patterns:
        value = re.sub(pattern, replacement, value, flags=re.IGNORECASE)
    return value


def _without_article(value: str) -> str:
    return re.sub(r"^(?:o|a|os|as|um|uma|uns|umas)\s+", "", _clean_phrase(value), flags=re.IGNORECASE)


def _contract(text: str) -> str:
    rules = ((r"\bde o\b", "do"), (r"\bde a\b", "da"), (r"\bde os\b", "dos"),
             (r"\bde as\b", "das"), (r"\bem o\b", "no"), (r"\bem a\b", "na"),
             (r"\bem os\b", "nos"), (r"\bem as\b", "nas"),
             (r"\ba o\b", "ao"), (r"\ba a\b", "à"), (r"\ba os\b", "aos"),
             (r"\ba as\b", "às"), (r"\bpor o\b", "pelo"), (r"\bpor a\b", "pela"),
             (r"\bpor os\b", "pelos"), (r"\bpor as\b", "pelas"))
    for pattern, replacement in rules:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    return text


# These are goal strategies, not finished missions. Each one has a different
# procedural route and remains conditioned on the event-linked target.
_STRATEGIES = {
    "investigar": (
        ("confrontar_registros", "Apurar a sequência dos fatos ligados a {target}, confrontar fontes e registrar evidências verificáveis.", ("preservar_registros", "comparar_versoes", "verificar_sequencia")),
        ("rastrear_indicios", "Rastrear indícios sobre {target}, comparar origens independentes e documentar a conclusão sustentada.", ("rastrear_indicios", "testar_origem", "registrar_conclusao")),
        ("verificar_testemunhos", "Verificar relatos sobre {target}, resolver divergências com dados disponíveis e registrar o que foi confirmado.", ("reunir_relatos", "confrontar_evidencias", "confirmar_achado")),
    ),
    "localizar": (
        ("triangular_pistas", "Cruzar pistas sobre {target}, eliminar incompatibilidades e confirmar sua posição.", ("reunir_pistas", "triangular_posicao", "confirmar_local")),
        ("seguir_rastro", "Seguir os sinais de {target}, verificar cada referência e comunicar a localização confirmada.", ("identificar_rastro", "verificar_referencias", "comunicar_posicao")),
        ("comparar_rotas", "Comparar rotas relacionadas a {target}, verificar um ponto de referência e registrar o local encontrado.", ("comparar_rotas", "checar_referencia", "registrar_local")),
    ),
    "recuperar": (
        ("retirada_segura", "Localizar {target}, avaliar as condições de retirada e registrar a entrega segura.", ("avaliar_acesso", "retirar_recurso", "confirmar_entrega")),
        ("cadeia_custodia", "Preservar a integridade de {target} durante a recuperação e documentar a transferência responsável.", ("localizar_recurso", "preservar_integridade", "registrar_transferencia")),
        ("recuperacao_por_etapas", "Planejar a recuperação de {target} por etapas e confirmar as condições antes da remoção.", ("planejar_retirada", "executar_etapas", "confirmar_recebimento")),
    ),
    "proteger": (
        ("reducao_exposicao", "Reduzir a exposição de {target}, estabelecer uma zona segura e verificar quando o risco cessar.", ("reduzir_exposicao", "estabelecer_zona", "verificar_seguranca")),
        ("defesa_em_camadas", "Organizar a proteção de {target}, manter uma rota de retirada e confirmar a segurança ao final.", ("organizar_defesa", "manter_retirada", "verificar_protecao")),
        ("protecao_coordenada", "Distribuir responsabilidades pela proteção de {target} e confirmar a cobertura dos pontos vulneráveis.", ("distribuir_papeis", "cobrir_pontos", "confirmar_cobertura")),
    ),
    "transportar": (
        ("rota_segmentada", "Conduzir {target} por trechos verificados, manter contato entre as equipes e confirmar a chegada.", ("verificar_trecho", "manter_contato", "confirmar_chegada")),
        ("rota_alternativa", "Definir uma rota alternativa para transportar {target} e registrar os pontos de transferência.", ("confirmar_rota", "contornar_bloqueio", "registrar_chegada")),
        ("custodia_de_transporte", "Acompanhar o transporte de {target}, registrar cada transferência e confirmar o recebimento.", ("definir_transferencias", "acompanhar_transporte", "confirmar_destino")),
    ),
    "reparar": (
        ("isolar_e_testar", "Isolar a falha ligada a {target}, corrigir a causa confirmada e testar a estabilidade.", ("isolar_falha", "corrigir_causa", "testar_estabilidade")),
        ("restauracao_controlada", "Restaurar {target} em etapas verificáveis e interromper a intervenção se surgir outra falha.", ("diagnosticar_sistema", "restaurar_etapa", "verificar_operacao")),
        ("reparo_com_contingencia", "Reparar {target}, manter uma condição de contingência e confirmar o funcionamento sob carga.", ("preparar_contingencia", "reparar_sistema", "testar_sob_carga")),
    ),
    "negociar": (
        ("termos_verificaveis", "Negociar termos sobre {target}, ouvir as partes e registrar a aceitação dos representantes.", ("ouvir_partes", "formular_termos", "registrar_aceitacao")),
        ("troca_de_concessoes", "Identificar os limites das partes sobre {target}, propor concessões compatíveis e documentar o acordo.", ("mapear_limites", "propor_concessoes", "documentar_acordo")),
        ("mediacao_escalonada", "Mediar a questão de {target}, resolver primeiro os pontos comuns e submeter as pendências à decisão conjunta.", ("estabelecer_pontos_comuns", "mediar_pendencias", "registrar_decisao")),
    ),
    "impedir": (
        ("interromper_causa", "Identificar o fator que mantém {target} em curso, interrompê-lo e verificar o efeito evitado.", ("localizar_etapa", "interromper_acao", "verificar_efeito")),
        ("conter_propagacao", "Conter {target}, limitar a propagação de seus efeitos e verificar se a exposição cessou.", ("conter_fonte", "limitar_propagacao", "verificar_exposicao")),
        ("prevenir_recorrencia", "Bloquear a condição que sustenta {target}, ativar uma salvaguarda e testar se o risco pode retornar.", ("identificar_condicao", "ativar_salvaguarda", "testar_recorrencia")),
    ),
    "explorar": (
        ("mapear_por_segmentos", "Mapear {target} por segmentos, registrar referências seguras e traçar uma rota de retorno.", ("inspecionar_segmento", "registrar_referencia", "verificar_retorno")),
        ("comparar_percursos", "Comparar percursos por {target}, verificar as condições encontradas e selecionar uma rota compatível.", ("levantar_percursos", "verificar_condicoes", "selecionar_rota")),
        ("exploracao_reversivel", "Avançar por {target} em etapas reversíveis, documentar mudanças e manter uma rota segura de retorno.", ("definir_limite_seguro", "avancar_reversivelmente", "confirmar_retorno")),
    ),
    "criar": (
        ("plano_em_etapas", "Definir etapas para responder a {target}, atribuir responsabilidades e obter aprovação dos envolvidos.", ("definir_etapas", "atribuir_responsaveis", "obter_aprovacao")),
        ("alternativas_comparadas", "Elaborar alternativas para {target}, comparar seus efeitos e selecionar uma proposta aceita pelas partes.", ("elaborar_alternativas", "comparar_efeitos", "selecionar_proposta")),
        ("implementacao_piloto", "Preparar um piloto para responder a {target}, definir critérios de interrupção e validar o resultado.", ("definir_criterios", "executar_piloto", "validar_resultado")),
    ),
}

_OBSTACLES = {
    "investigar": ("Os registros sobre {target} estão incompletos e precisam ser preservados antes do confronto.", "Duas fontes sobre {target} apresentam versões incompatíveis.", "Uma evidência ligada a {target} pode ser alterada antes da verificação."),
    "localizar": ("As pistas de {target} apontam para posições diferentes.", "O último sinal de {target} é incompleto e a área exige confirmação de acesso.", "As referências para {target} mudam durante a busca."),
    "recuperar": ("O acesso a {target} exige confirmar as condições de retirada.", "A remoção de {target} pode danificar o recurso se a sequência for ignorada.", "A rota de retirada de {target} tem um ponto de passagem não confirmado."),
    "proteger": ("A exposição de {target} pode mudar enquanto a equipe organiza a proteção.", "A rota de retirada de {target} ainda precisa ser verificada.", "Os recursos para proteger {target} precisam cobrir todos os pontos vulneráveis."),
    "transportar": ("Um trecho da rota de {target} ainda não foi confirmado.", "Um bloqueio pode interromper o transporte de {target}.", "O contato entre as equipes durante o transporte de {target} pode falhar."),
    "reparar": ("A origem da falha em {target} ainda precisa ser isolada.", "O teste de {target} pode revelar uma falha secundária.", "A contingência disponível para {target} é limitada durante o reparo."),
    "negociar": ("As partes divergem sobre {target} e ainda não aceitaram critérios comuns.", "Um termo sobre {target} depende de informação que falta confirmar.", "As concessões relativas a {target} podem redistribuir responsabilidades."),
    "impedir": ("O fator que pode agravar {target} ainda não foi isolado.", "A contenção de {target} precisa ocorrer antes que seus efeitos avancem.", "Uma salvaguarda contra o risco ligado a {target} pode falhar sem uma alternativa."),
    "explorar": ("O acesso a {target} ainda não foi confirmado.", "As referências para mapear {target} são incompletas e o retorno precisa permanecer seguro.", "As condições de {target} podem mudar antes que a rota seja verificada."),
    "criar": ("Os envolvidos ainda divergem sobre os requisitos para responder a {target}.", "As alternativas para {target} dependem de limites ainda não acordados.", "O piloto de resposta a {target} não pode avançar sem critério de interrupção."),
}

_REWARDS = {
    "investigar": ("o relatório verificado sobre {target} fica disponível às partes responsáveis", "as evidências preservadas sobre {target} podem orientar a decisão seguinte", "a conclusão documentada sobre {target} permite encerrar a apuração"),
    "localizar": ("a posição confirmada de {target} é comunicada a quem aguarda a informação", "o percurso até {target} fica registrado para a equipe responsável", "a localização verificada de {target} permite iniciar a próxima etapa"),
    "recuperar": ("o recebimento seguro de {target} fica registrado", "a integridade de {target} é confirmada antes da transferência", "a entrega verificada de {target} libera o recurso para o uso previsto"),
    "proteger": ("a condição segura de {target} é confirmada às pessoas envolvidas", "o plano de proteção de {target} fica disponível à equipe responsável", "a segurança verificada de {target} permite retomar a atividade afetada"),
    "transportar": ("a chegada de {target} é confirmada a quem aguarda o grupo", "os pontos de transferência de {target} ficam registrados", "a entrega confirmada de {target} libera a equipe para a etapa seguinte"),
    "reparar": ("o teste de estabilidade de {target} fica registrado", "a operação de {target} é liberada após a verificação", "a contingência para {target} permanece disponível até a confirmação final"),
    "negociar": ("os termos aceitos sobre {target} ficam registrados pelas partes", "as responsabilidades acordadas sobre {target} são confirmadas pelos representantes", "o acordo verificado sobre {target} permite iniciar a etapa aprovada"),
    "impedir": ("a interrupção do risco ligado a {target} é verificada", "a salvaguarda contra {target} fica documentada para as pessoas afetadas", "a confirmação de que {target} não avançou permite retomar as atividades protegidas"),
    "explorar": ("o mapa verificado de {target} fica disponível às próximas equipes", "as referências e a rota de retorno de {target} são registradas", "a rota confirmada por {target} permite planejar a próxima etapa"),
    "criar": ("as etapas aprovadas para responder a {target} ficam registradas", "a proposta para {target} pode avançar com recursos autorizados", "o piloto validado para {target} fornece critérios à etapa seguinte"),
}

_TITLES = {
    "investigar": ("Apuração de {target}", "Evidências sobre {target}", "A origem de {target}", "Registros de {target}", "Pistas sobre {target}", "Verificação de {target}"),
    "localizar": ("Rastro de {target}", "Busca por {target}", "Onde está {target}?", "Coordenadas de {target}", "Sinais de {target}", "Localização de {target}"),
    "recuperar": ("Resgate de {target}", "Retirada de {target}", "Recuperação de {target}", "Integridade de {target}", "Entrega de {target}", "Retorno de {target}"),
    "proteger": ("Proteção de {target}", "Zona segura: {target}", "Risco ao redor de {target}", "Manter {target} a salvo", "Cobertura de {target}", "Segurança de {target}"),
    "transportar": ("Rota de {target}", "Chegada segura: {target}", "Trajeto de {target}", "Transferência de {target}", "Conduzir {target}", "Percurso de {target}"),
    "reparar": ("Diagnóstico de {target}", "Reparo de {target}", "Estabilidade de {target}", "Restaurar {target}", "Teste de {target}", "Retomar {target}"),
    "negociar": ("Termos sobre {target}", "Mediação de {target}", "Acordo sobre {target}", "Pontos em comum: {target}", "Concessões sobre {target}", "Decisão conjunta: {target}"),
    "impedir": ("Conter o risco de {target}", "Interromper {target}", "Antes que {target} avance", "Salvaguarda: {target}", "Risco em curso: {target}", "Bloquear {target}"),
    "explorar": ("Mapa de {target}", "Rota de retorno: {target}", "Percurso por {target}", "Explorar {target}", "Referências de {target}", "Acesso a {target}"),
    "criar": ("Plano para {target}", "Etapas para {target}", "Proposta: {target}", "Alternativas para {target}", "Piloto para {target}", "Aprovação de {target}"),
}

_DIFFICULTY = {
    "investigar": {
        "Fácil": ("consultar uma fonte principal e registrar a evidência", "Há uma fonte principal disponível; a equipe precisa confirmar a evidência antes de concluir.", "Se a evidência não for suficiente, a conclusão fica pendente e a investigação pode ser retomada."),
        "Médio": ("confrontar duas fontes independentes e verificar a sequência", "Duas fontes divergem e precisam ser confrontadas antes de validar a sequência.", "Sem a comparação das fontes, a causa permanece sem confirmação."),
        "Difícil": ("preservar uma cópia, confrontar fontes e registrar as incertezas", "Uma evidência pode ser alterada, o prazo é curto e a equipe precisa preservar cópia antes do confronto.", "Se a verificação falhar, a causa permanece incerta e as decisões baseadas nela podem ser adiadas."),
    },
    "localizar": {
        "Fácil": ("confirmar a pista principal e registrar a posição", "Uma pista principal está disponível, mas a posição ainda precisa ser confirmada.", "Sem confirmação da pista, o alvo permanece sem localização segura."),
        "Médio": ("triangular duas referências e confirmar a posição", "Duas referências apontam para locais diferentes e ambas precisam ser verificadas.", "Se as referências não forem conciliadas, a posição permanece incerta."),
        "Difícil": ("triangular referências, preparar uma rota alternativa e confirmar o local", "As referências mudam durante a busca e a janela de acesso é curta; uma rota alternativa precisa permanecer disponível.", "Se a janela se fechar antes da confirmação, o alvo continuará sem localização segura."),
    },
    "recuperar": {
        "Fácil": ("verificar a condição do recurso e confirmar o recebimento", "O acesso está identificado; a condição do recurso precisa ser conferida antes da retirada.", "Se a condição não puder ser confirmada, a retirada deve aguardar para evitar danos."),
        "Médio": ("liberar o acesso, preservar a integridade e registrar a transferência", "O acesso está restrito e a retirada pode danificar o recurso se a sequência não for respeitada.", "Sem uma transferência confirmada, o recurso não pode ser considerado recuperado."),
        "Difícil": ("isolar a rota, preservar uma contingência e confirmar a integridade após a retirada", "A rota é limitada, o recurso pode se deteriorar e só há uma contingência para uma falha durante a retirada.", "Se a operação falhar, o recurso permanece indisponível e a contingência será consumida."),
    },
    "proteger": {
        "Fácil": ("estabelecer um perímetro seguro e confirmar a condição protegida", "Um perímetro inicial pode ser organizado antes que a exposição mude.", "Se o perímetro não puder ser confirmado, a atividade protegida permanece suspensa."),
        "Médio": ("cobrir os pontos vulneráveis, manter uma saída e verificar a segurança", "As condições podem mudar e a rota de retirada precisa continuar disponível.", "Sem cobertura confirmada, as pessoas ou locais permanecem expostos."),
        "Difícil": ("distribuir cobertura por etapas, reservar recursos e testar uma rota de contingência", "Há vários pontos vulneráveis, os recursos são limitados e uma retirada alternativa precisa estar pronta.", "Se a cobertura falhar, a exposição continua e a equipe precisa acionar a retirada de contingência."),
    },
    "transportar": {
        "Fácil": ("verificar o trecho principal e confirmar a chegada", "O trecho principal está definido; a equipe precisa confirmar sua condição antes da partida.", "Sem confirmação da chegada, a transferência não pode ser encerrada."),
        "Médio": ("verificar cada trecho, manter contato e registrar a transferência", "Um bloqueio pode interromper a rota e o contato entre as equipes precisa ser mantido.", "Se o contato for perdido, a transferência fica pendente até localizar o grupo."),
        "Difícil": ("sincronizar transferências, manter rota alternativa e confirmar a chegada", "A rota pode fechar durante o trajeto, os recursos são limitados e as equipes precisam coordenar pontos de transferência.", "Se o trajeto principal falhar, a alternativa precisa ser acionada antes que o grupo fique isolado."),
    },
    "reparar": {
        "Fácil": ("isolar a falha conhecida e testar o funcionamento", "A falha principal foi delimitada; um teste simples precisa confirmar o reparo.", "Se o teste falhar, o sistema permanece indisponível até nova verificação."),
        "Médio": ("identificar a causa, corrigir a falha e verificar estabilidade", "A causa ainda é incerta e o teste pode revelar uma falha secundária.", "Sem estabilidade confirmada, o sistema não deve voltar à operação."),
        "Difícil": ("isolar causas, preservar uma contingência e testar o sistema sob carga", "Há causas possíveis concorrentes, poucas peças de reposição e um prazo antes da próxima operação.", "Se o reparo não passar no teste, a contingência deve sustentar o serviço essencial."),
    },
    "negociar": {
        "Fácil": ("registrar um termo comum e obter a aceitação das partes", "As partes aceitam dialogar, mas um termo ainda precisa de confirmação.", "Sem aceitação explícita, o acordo não produz efeito para as partes."),
        "Médio": ("comparar prioridades, definir responsabilidades e registrar o acordo", "As partes discordam sobre prioridades e nenhuma aceita termos sem responsabilidades claras.", "Se as responsabilidades não forem aceitas, o impasse permanece aberto."),
        "Difícil": ("negociar concessões, proteger os limites de cada parte e ratificar etapas verificáveis", "As concessões afetam grupos diferentes, há prazo para decisão e nenhum representante pode aprovar sozinho.", "Se a ratificação falhar, os termos provisórios não entram em vigor e o impasse continua."),
    },
    "impedir": {
        "Fácil": ("interromper o fator identificado e confirmar que o efeito cessou", "O fator imediato foi identificado; uma verificação precisa confirmar a interrupção.", "Se a interrupção não for confirmada, a equipe mantém a contenção ativa."),
        "Médio": ("conter o efeito, bloquear sua propagação e verificar a salvaguarda", "A causa ainda não foi isolada e o efeito seguinte pode se propagar.", "Sem uma salvaguarda verificada, o risco permanece ativo."),
        "Difícil": ("interromper a sequência, ativar uma salvaguarda e testar a não recorrência", "A propagação é iminente, os recursos de contenção são limitados e a equipe precisa manter uma opção de reversão.", "Se a contenção falhar, a consequência prevista pode avançar antes da recuperação dos recursos."),
    },
    "explorar": {
        "Fácil": ("mapear a rota principal e confirmar um caminho de retorno", "A rota inicial está disponível; a equipe precisa verificar um ponto antes de avançar.", "Se o retorno não puder ser confirmado, a exploração é interrompida com a posição registrada."),
        "Médio": ("verificar segmentos, registrar referências e manter uma rota segura", "O acesso é incerto e as referências precisam ser comparadas durante o percurso.", "Sem referências confiáveis, a equipe não avança para o próximo segmento."),
        "Difícil": ("mapear segmentos, preservar recursos e validar uma rota alternativa de retorno", "As condições podem mudar, os recursos são limitados e a equipe precisa manter uma rota de contingência.", "Se a rota principal ficar indisponível, a contingência precisa permitir retorno sem perder os registros."),
    },
    "criar": {
        "Fácil": ("redigir uma proposta, atribuir responsáveis e obter aprovação", "Os requisitos principais estão definidos; as responsabilidades ainda precisam ser registradas.", "Sem aprovação, a proposta não recebe recursos nem entra em execução."),
        "Médio": ("comparar alternativas, acordar responsabilidades e validar os critérios", "Os envolvidos têm prioridades diferentes e precisam aceitar limites verificáveis.", "Se os critérios não forem aprovados, o plano permanece em revisão."),
        "Difícil": ("comparar alternativas, executar um piloto limitado e aprovar critérios de interrupção", "Os recursos são limitados, os efeitos precisam ser medidos e o piloto deve poder ser interrompido sem ampliar o risco.", "Se o piloto exceder os limites, a equipe interrompe a execução e registra o que precisa ser revisto."),
    },
}

_RISK = {
    "Fácil": "com uma etapa operacional e uma verificação final",
    "Médio": "com etapas dependentes e confirmação de dois critérios",
    "Difícil": "com etapas dependentes, reserva de contingência e validação antes do agravamento do risco",
}

_OBSTACLE_LINK_TERMS = {
    "investigar": ("registro", "fonte", "evidencia", "relato", "versao", "verific", "confront"),
    "localizar": ("pista", "sinal", "referencia", "posicao", "acesso", "busca", "rota"),
    "recuperar": ("acesso", "retirada", "remocao", "integridade", "recurso", "transferencia"),
    "proteger": ("expos", "segur", "rota", "proteg", "cobert", "vulner", "risco", "retirada", "recurs"),
    "transportar": ("trecho", "bloqueio", "contato", "transport", "rota", "transfer", "equipe"),
    "reparar": ("falha", "teste", "contingencia", "reparo", "sistema", "estabilidade"),
    "negociar": ("parte", "termo", "inform", "concess", "responsabil", "criter", "acordo"),
    "impedir": ("fator", "risco", "contenc", "salvaguarda", "propaga", "efeito", "expos"),
    "explorar": ("acesso", "referenc", "rota", "condic", "retorno", "percurso", "segment"),
    "criar": ("envolvid", "alternativ", "criter", "piloto", "requisit", "responsabil", "proposta"),
}
_OBSTACLE_ISSUE_GROUPS = {
    "investigar": (("evidenc", "registro", "preserv", "alter"), ("fonte", "relato", "versao", "diverg", "incompat")),
    "localizar": (("pista", "sinal", "referenc", "posicao"), ("acesso", "area"), ("rota", "retorno")),
    "recuperar": (("acesso", "retirada", "remocao"), ("integridade", "dano", "recurso"), ("rota", "transfer")),
    "proteger": (("expos", "vulner", "cobert", "perimetro"), ("rota", "retirada"), ("recurs", "alternativa")),
    "transportar": (("trecho", "rota", "bloqueio"), ("contato", "equipe"), ("transfer", "chegada")),
    "reparar": (("falha", "causa", "isolar"), ("teste", "estabilidade"), ("contingencia", "recurso", "peca")),
    "negociar": (("parte", "prioridade", "diverg"), ("termo", "inform", "criter"), ("concess", "responsabil", "acordo")),
    "impedir": (("fator", "causa", "isol"), ("risco", "contenc", "propaga", "efeito"), ("salvaguarda", "revers", "alternativa")),
    "explorar": (("acesso", "entrada"), ("referenc", "segment", "percurso", "condic"), ("rota", "retorno", "contingencia")),
    "criar": (("requisit", "responsabil", "envolvid"), ("alternativ", "efeito", "criter"), ("piloto", "interrup", "recurso")),
}
_INTERFERENCE_TERMS = ("nao", "incomplet", "diverg", "bloque", "interromp", "limitad", "restrit",
                       "precisa", "pode", "falh", "curta", "muda", "conflit", "ainda", "exige",
                       "risco", "vulner", "ausente", "danific", "depende", "dificil", "perde", "falt")
_MASCULINE_NOUNS = {_fold(value) for value in ("mapa", "sistema", "problema", "clima", "programa", "planeta", "tema", "idioma", "dia", "drama", "dilema", "fantasma")}
_FEMININE_NOUNS = {_fold(value) for value in ("equipe", "cidade", "ponte", "carta", "nave", "runa", "floresta", "ameaça", "criatura", "aldeia", "missão", "questão", "recompensa", "contingência", "referência", "evidência", "informação", "decisão", "expedição", "operação", "localização", "organização", "estação", "região", "proposta", "alternativa", "proteção", "conclusão", "posição", "transferência", "consequência")}


def _typed_target(intent: str, plan: NarrativePlan, narrative: dict, context: dict | None) -> str:
    facts = (context or {}).copy()
    event_kind = facts.get("event_kind") or (narrative.get("facts") or {}).get("event_kind", "")
    def entity(value: str) -> str:
        bare = _without_article(value)
        if _fold(bare).startswith("equipe ") or _fold(bare) == "equipe":
            return "a " + bare
        return _noun_phrase(bare)

    subject = entity(facts.get("subject") or ("" if context else narrative.get("actor", "")))
    obj = entity(facts.get("object") or ("" if context else narrative.get("entity", "")))
    place = entity(facts.get("place") or ("" if context else narrative.get("location", "")))
    event = _without_article(facts.get("event") or narrative.get("event", ""))
    if intent == "explorar":
        return place or obj or event or _without_article(plan.target)
    if intent == "localizar":
        return obj or place or subject or _without_article(plan.target)
    if intent == "investigar":
        return obj or event or subject or _without_article(plan.target)
    if intent == "recuperar":
        return obj or subject or _without_article(plan.target)
    if intent == "proteger":
        if event_kind in {"threat", "damage", "failure", "isolation", "control", "rebellion"}:
            return obj or subject or _without_article(plan.target)
        if obj:
            return f"pessoas envolvidas na questão de {obj}"
        return subject or place or _without_article(plan.target)
    if intent == "transportar":
        if event_kind == "missing":
            return obj or subject or _without_article(plan.target)
        if context is None:
            return obj or subject or _without_article(plan.target)
        human_roles = ("equipe", "grupo", "pessoa", "explorador", "tripula", "morador", "colono", "caravana", "mensageiro", "anão", "anões", "humano", "androide", "viajante", "representante")
        candidate = subject if any(term in _fold(subject) for term in human_roles) else "o grupo responsável pela resposta"
        return candidate
    if intent == "reparar":
        return obj or subject or _without_article(plan.target)
    if intent in {"negociar", "criar"}:
        if event_kind == "rebellion" and subject and obj:
            return f"convivência entre {subject} e {obj}"
        return obj or subject or _without_article(plan.target)
    if intent == "impedir":
        if event_kind == "threat":
            return f"ameaça contra {obj}" if obj else event
        if event_kind == "dispute":
            return f"escalada da disputa por {obj}" if obj else event
        if event_kind in {"failure", "alteration", "control", "isolation", "rebellion"}:
            return f"agravamento do problema em {obj}" if obj else event
        return f"agravamento relacionado a {obj or event or subject}"
    return _without_article(plan.target)


def _title(intent: str, target: str, rng) -> str:
    options = [template.format(target=target) for template in _TITLES[intent]]
    fitting = [option for option in options if len(option) <= 72]
    if fitting:
        return rng.choice(fitting)
    # Keep a complete, meaningful head rather than slicing the middle of an entity.
    heads = {"investigar": "Apurar", "localizar": "Localizar", "recuperar": "Recuperar",
             "proteger": "Proteger", "transportar": "Transportar", "reparar": "Reparar",
             "negociar": "Negociar", "impedir": "Conter", "explorar": "Explorar", "criar": "Planejar"}
    words = target.split()
    title = heads[intent]
    for word in words:
        candidate = f"{title} {word}"
        if len(candidate) > 72:
            break
        title = candidate
    return title


def _agreement_error(text: str) -> bool:
    """Catch common determiner gender/number mismatches with conservative PT rules."""
    folded = _fold(text)
    for match in re.finditer(r"\b(o|a|os|as|um|uma|uns|umas)\s+([a-z]+)\b", folded):
        article, noun = match.groups()
        if article in {"a", "ao"} and noun in {"salvo", "bordo", "tempo", "favor", "distancia", "nao"}:
            continue
        plural_article = article in {"os", "as", "uns", "umas"}
        article_feminine = article in {"a", "as", "uma", "umas"}
        noun_plural = noun.endswith("s") and noun not in {"lapis", "mais", "menos", "depois"}
        base = noun[:-1] if noun_plural else noun
        # Suffixes are not a reliable gender/number label in Portuguese:
        # numerals ("os quatro"), common-gender nouns ("os cientistas") and
        # masculine words ending in -a ("o sistema") are valid. Only flag a
        # mismatch when the small project lexicon supplies an explicit gender.
        if base in _FEMININE_NOUNS:
            feminine = True
        elif base in _MASCULINE_NOUNS:
            feminine = False
        else:
            continue
        gender_known = True
        if gender_known and (article_feminine != feminine or plural_article != noun_plural):
            return True
    return False


def compose_narrative(bundle: dict, *, intent: str, rng, context: dict | None, difficulty: str,
                      seed: int | None = None) -> tuple[dict, dict]:
    """Select a typed target, a compatible strategy and a difficulty-specific plan."""
    bundle = dict(bundle)
    plan = bundle["plan"]
    narrative = deepcopy(bundle["narrative"])
    difficulty = difficulty if difficulty in {"Fácil", "Médio", "Difícil"} else "Médio"
    source_event = _clean_phrase((context or {}).get("event") or narrative.get("event", ""))
    target = _typed_target(intent, plan, narrative, context)
    target = _noun_phrase(_clean_phrase(target))
    if not target:
        raise ValueError("target_empty_after_typed_composition")
    plan.target = target

    selection_rng = rng
    if seed is not None:
        scope = f"combinatorial-v2:{seed}:{(context or {}).get('id', '')}:{intent}:{difficulty}"
        stable_seed = int.from_bytes(hashlib.blake2b(scope.encode("utf-8"), digest_size=8).digest(), "big")
        selection_rng = random.Random(stable_seed)

    strategy_id, objective_template, base_route = selection_rng.choice(_STRATEGIES[intent])
    requirement, difficulty_obstacle, failure_consequence = _DIFFICULTY[intent][difficulty]
    objective = _contract(objective_template.format(target=target))
    obstacle_options = [item.format(target=target) for item in _OBSTACLES[intent]]
    issue_groups = _OBSTACLE_ISSUE_GROUPS[intent]
    base_issue_options = [{index for index, group in enumerate(issue_groups)
                           if any(term in _fold(item) for term in group)} for item in obstacle_options]
    difficulty_issues = {index for index, group in enumerate(issue_groups)
                         if any(term in _fold(difficulty_obstacle) for term in group)}
    overlap_scores = [len(difficulty_issues.intersection(item_issues)) for item_issues in base_issue_options]
    min_overlap = min(overlap_scores)
    least_redundant = [item for item, score in zip(obstacle_options, overlap_scores) if score == min_overlap]
    obstacle_base = selection_rng.choice(least_redundant)
    if difficulty == "Fácil":
        obstacle_clauses = (obstacle_base, difficulty_obstacle)
        resource = "uma referência operacional e tempo para recuar"
        risk = "baixo e reversível até a verificação final"
        route = base_route[:2]
    elif difficulty == "Médio":
        obstacle_clauses = (obstacle_base, difficulty_obstacle)
        resource = "referências independentes e uma rota de continuidade"
        risk = "moderado até a confirmação dos critérios"
        route = base_route
    else:
        obstacle_clauses = (obstacle_base, difficulty_obstacle,
                            f"A equipe dispõe de uma única contingência; usá-la antes de validar {target} deixa a etapa final sem alternativa")
        resource = "um recurso de reserva, uma alternativa operacional e confirmação por etapas"
        risk = "elevado se o prazo ou a contingência forem perdidos"
        route = base_route + ("validar_contingencia",)

    objective = _contract(objective.rstrip(" .") + f". O plano prevê {len(route)} etapas, com {resource}; o risco é {risk}.")
    obstacle_clauses = tuple(clause for clause in obstacle_clauses if clause.strip())
    obstacle = _contract(" ".join(clause.strip().rstrip(".") + "." for clause in obstacle_clauses))
    reward = _contract(selection_rng.choice(_REWARDS[intent]).format(target=target))
    title = _contract(_title(intent, target, selection_rng))
    setting = _clean_phrase((context or {}).get("setting") or narrative.get("context_label", ""))
    typed_event = source_event or narrative.get("event", "")
    if context and context.get("event"):
        # Keep the selected source premise intact; the generic semantic-frame
        # expansion often adds a second, unverified problem to the same context.
        base_context = context["event"].strip().rstrip(" .")
        affected = str((context.get("causal_relation") or {}).get("affected") or context.get("object") or "").strip()
        if affected and _fold(affected) not in _fold(base_context):
            affected = _noun_phrase(_without_article(affected))
            base_context += f". O acontecimento afeta {affected}"
        consequence = failure_consequence
        realized_context = base_context + ". " + consequence
    else:
        consequence = failure_consequence
        realized_context = narrative.get("context", "").strip().rstrip(" .") + ". " + consequence

    narrative.update({
        "event": typed_event,
        "title": title,
        "objective": objective,
        "success": {
            "investigar": f"a equipe registrar evidências sobre {target} e validar a conclusão",
            "localizar": f"a equipe confirmar a localização de {target} e comunicar o resultado",
            "recuperar": f"a equipe confirmar a retirada segura de {target} e registrar o recebimento",
            "proteger": f"a equipe confirmar a proteção de {target} e verificar o fim do risco imediato",
            "transportar": f"a equipe confirmar a chegada de {target} e registrar o recebimento",
            "reparar": f"a equipe concluir o reparo de {target} e verificar a estabilidade",
            "negociar": f"as partes registrarem termos verificáveis sobre {target}",
            "impedir": f"a equipe interromper o risco ligado a {target} e verificar que ele não prossegue",
            "explorar": f"a equipe concluir o mapeamento de {target} e registrar uma rota de retorno",
            "criar": f"os envolvidos aprovarem um plano para responder a {target} com etapas registradas",
        }[intent],
        "obstacle": obstacle,
        "reward": reward,
        "consequence": consequence,
        "context": realized_context,
        "causal_strategy": strategy_id,
        "causal_route": list(route),
        "composition_version": "combinatorial-v2",
        "causal_structure": {
            "trigger": typed_event,
            "cause": "não inferida: a fonte não fornece uma relação causal verificada",
            "event_kind": (context or {}).get("event_kind") or (narrative.get("facts") or {}).get("event_kind", "unspecified"),
            "central_problem": typed_event,
            "intent": intent,
            "strategy": strategy_id,
            "goal": objective,
            "obstacle": obstacle,
            "consequence": consequence,
            "reward_condition": f"etapas de {intent} para {target} concluídas e resultado confirmado",
        },
        "difficulty_plan": {
            "level": difficulty,
            "step_count": len(route),
            "obstacle_count": len(obstacle_clauses),
            "risk": risk,
            "required_resources": resource,
            "failure_consequence": failure_consequence,
            "requirements": requirement,
            "obstacles": list(obstacle_clauses),
        },
        "composition_components": {
            "setting": setting,
            "entity": target,
            "initial_event": typed_event,
            "conflict": typed_event,
            "target": target,
            "intent": intent,
            "strategy": strategy_id,
            "obstacle": obstacle,
            "consequence": consequence,
            "reward": reward,
        },
    })
    plan.obstacle = obstacle
    plan.success = narrative["success"]
    plan.reward = reward
    bundle["narrative"] = narrative
    return bundle, {"strategy": strategy_id, "causal_route": route, "intent": intent,
                    "difficulty": difficulty, "obstacle_count": len(obstacle_clauses)}


def validate_combinatorial_realization(*, request: dict, plan: NarrativePlan, narrative: dict, fields: dict) -> list[str]:
    """Conservative checks for explicit type, event, entity, difficulty and text invariants."""
    errors: list[str] = []
    structure = narrative.get("causal_structure", {})
    difficulty_plan = narrative.get("difficulty_plan", {})
    if not structure:
        return ["causal_structure_missing"]
    if fields.get("TEMA") != request.get("theme") or fields.get("TIPO") != request.get("mission_type") or fields.get("DIFICULDADE") != request.get("difficulty"):
        errors.append("request_parameters_changed")
    intent = plan.intent
    if intent not in allowed_intents_for_type(request.get("mission_type", "")):
        errors.append("goal_incompatible_with_mission_type")
    goal = _fold(fields.get("OBJETIVO", ""))
    obstacle = _fold(fields.get("OBSTACULO", ""))
    reward = _fold(fields.get("RECOMPENSA", ""))
    context_text = _fold(fields.get("CONTEXTO", ""))
    target = _fold(plan.target)
    tokens = {x for x in re.findall(r"[a-z0-9]+", target) if len(x) > 2 and x not in {"para", "sobre", "entre", "local", "rota", "origem", "causa", "regiao", "equipe", "resposta"}}
    if not tokens or not any(token in goal for token in tokens):
        errors.append("goal_disconnected_from_target")
    if not tokens or not any(token in obstacle for token in tokens):
        errors.append("obstacle_irrelevant_to_goal")
    obstacle_terms = _OBSTACLE_LINK_TERMS.get(intent, ())
    if obstacle_terms and not any(term in obstacle for term in obstacle_terms):
        errors.append("obstacle_does_not_interfere_with_goal")
    if not any(term in obstacle for term in _INTERFERENCE_TERMS):
        errors.append("obstacle_has_no_interference_condition")
    if not tokens or not any(token in reward for token in tokens):
        errors.append("reward_disconnected_from_target")
    trigger = _fold(structure.get("trigger", ""))
    trigger_tokens = {x for x in re.findall(r"[a-z0-9]+", trigger) if len(x) > 4}
    if trigger and not trigger_tokens.intersection(set(re.findall(r"[a-z0-9]+", context_text))):
        errors.append("initial_event_missing_from_context")
    facts = narrative.get("facts", {}) or {}
    source_entities = [facts.get(key, "") for key in ("object", "subject", "place") if facts.get(key)]
    source_entities.extend(narrative.get(key, "") for key in ("entity", "actor", "location") if narrative.get(key))
    source_tokens = {token for entity in source_entities for token in re.findall(r"[a-z0-9]+", _fold(entity)) if len(token) > 2}
    if trigger and not tokens.intersection(source_tokens | trigger_tokens):
        errors.append("goal_not_linked_to_initial_event")
    if not structure.get("strategy") or not structure.get("reward_condition"):
        errors.append("causal_dependencies_missing")
    if structure.get("intent") != intent or structure.get("goal") != narrative.get("objective") or structure.get("obstacle") != narrative.get("obstacle"):
        errors.append("causal_component_mismatch")
    if difficulty_plan.get("level") != request.get("difficulty"):
        errors.append("difficulty_plan_mismatch")
    expected_steps = {"Fácil": 2, "Médio": 3, "Difícil": 4}.get(request.get("difficulty"))
    if expected_steps is not None and difficulty_plan.get("step_count") != expected_steps:
        errors.append("difficulty_step_count_mismatch")
    if not difficulty_plan.get("required_resources") or not difficulty_plan.get("failure_consequence"):
        errors.append("difficulty_resources_or_failure_missing")
    if _fold(request.get("difficulty", "")) not in _fold(fields.get("CONTEXTO", "") + " " + fields.get("OBJETIVO", "") + " " + fields.get("OBSTACULO", "")):
        # The explicit field remains authoritative; ensure level-specific conditions
        # survive in the prose even though the level label itself is a separate tag.
        objective_text = _fold(narrative.get("objective", ""))
        resources_text = _fold(str(difficulty_plan.get("required_resources", "")))
        risk_text = _fold(str(difficulty_plan.get("risk", "")))
        if not difficulty_plan.get("requirements") or resources_text not in objective_text or risk_text not in objective_text:
            errors.append("difficulty_effect_not_realized")
    folded_goal = _fold(fields.get("OBJETIVO", ""))
    if re.search(r"\b(?:um plano para um plano|um acordo sobre um acordo|uma proposta para uma proposta|um objetivo de um objetivo)\b", folded_goal):
        errors.append("nested_semantic_redundancy")
    prose = " ".join(fields.get(key, "") for key in ("TITULO", "CONTEXTO", "OBJETIVO", "OBSTACULO", "RECOMPENSA"))
    if re.search(r"\b(?:de|em|a|por)\s+(?:o|a|os|as)\s+", _fold(prose)):
        errors.append("uncontracted_article_preposition")
    if any(re.search(r"\b([\wÀ-ÿ]+)(?:\s+\1){1,}\b", _fold(fields.get(key, "")))
           for key in ("TITULO", "CONTEXTO", "OBJETIVO", "OBSTACULO", "RECOMPENSA")):
        errors.append("repeated_word")
    if re.search(r"\b(magos rivais foi|circunstancias .* continuaria|a anoes|o anoes|movê-lo)\b", fields.get("OBJETIVO", "") + " " + fields.get("RECOMPENSA", ""), re.IGNORECASE):
        errors.append("agreement_or_interpolation_error")
    if any(_agreement_error(fields.get(key, "")) for key in ("TITULO", "CONTEXTO", "OBJETIVO", "OBSTACULO", "RECOMPENSA")):
        errors.append("agreement_or_interpolation_error")
    if len(fields.get("TITULO", "")) > 72 or re.search(r"\b(?:de|para|sobre|em|no|na|por|com|entre|até|ao|à)$|:$", fields.get("TITULO", ""), re.IGNORECASE):
        errors.append("incomplete_title")
    return errors
