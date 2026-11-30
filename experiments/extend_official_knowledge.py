"""Add original compositional knowledge profiles for the official product scope."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "backend" / "hybrid" / "world_knowledge.json"


def make_frame(domain: str, index: int, role: str, place: str, event: str,
               conflict: str, entity: str, motivation: str, consequence: str,
               obstacle: str, reward: str, threat: str, survival_target: str) -> dict:
    return {
        "id": f"{domain}_causal_{index:02d}",
        "role": role, "place": place, "event": event, "conflict": conflict,
        "entity": entity, "motivation": motivation, "consequence": consequence,
        "obstacle": obstacle, "reward": reward, "threat": threat,
        "survival_target": survival_target,
    }


DOMAINS = [
    {
        "id": "quest_fantasy", "label": "Fantasia",
        "aliases": ["fantasia", "fantasioso", "mundo de fantasia", "fantasia magica"],
        "roles": ["maga", "guardiao de ruinas", "curandeira arcana", "mensageiro real", "druida", "caçadora de criaturas"],
        "places": ["bosque encantado", "torre arcana", "ruinas antigas", "fronteira do reino magico"],
        "objects": ["reliquia encantada", "runa de protecao", "mapa de trilhas feericas", "frasco de essencia", "selo magico"],
        "events": ["ritual de protecao", "vigilia diante das ruinas", "travessia do bosque encantado", "conselho entre reinos"],
        "risks": ["uma maldicao se espalha pelas trilhas", "uma criatura guarda a passagem", "a runa de protecao perdeu seu brilho", "duas reliquias foram trocadas"],
        "story_frames": [
            make_frame("fantasy",1,"maga","torre arcana","o ritual de protecao comeca ao anoitecer","a runa de protecao perdeu seu brilho antes do ritual","runa de protecao","restabelecer o selo antes que a protecao cesse","as aldeias vizinhas ficam expostas a criaturas da neblina","os simbolos da runa estao incompletos e precisam ser comparados com o arquivo arcano","a ordem arcana concede acesso ao arquivo de encantamentos","criatura da neblina","abrigo protegido e essencias para a travessia"),
            make_frame("fantasy",2,"guardiao de ruinas","ruinas antigas","uma exploradora nao retornou da camara das fontes","marcas recentes indicam que uma criatura fechou a passagem","trilha ate a camara das fontes","encontrar a exploradora e confirmar uma rota segura","a equipe perde contato com quem mapeia as ruinas","as marcas da criatura mudam com a luz e a entrada exige uma rota alternativa","a exploradora compartilha o mapa recuperado e a guilda reconhece o grupo","guardiao de pedra","a exploradora e a rota segura de retorno"),
            make_frame("fantasy",3,"curandeira arcana","bosque encantado","as plantas do bosque mudam de forma durante a colheita","uma maldicao altera os sinais usados para distinguir as especies","ervas de cura identificadas","verificar a origem do encantamento e catalogar as plantas seguras","a comunidade pode perder sua fonte de remedios","as anotacoes do herbario contradizem os sinais encontrados no bosque","a comunidade preserva o herbario e compartilha os remedios identificados","forma encantada hostil","agua potavel e plantas identificadas para a noite"),
            make_frame("fantasy",4,"mensageiro real","fronteira do reino magico","dois mensageiros chegam com lacres reais diferentes","uma copia encantada da ordem pode iniciar um conflito entre reinos","origem dos lacres reais","apurar qual mensagem e autentica antes da reuniao dos reinos","uma mobilizacao equivocada ameaca a fronteira","o selo muda de aparencia quando fica perto de magia ativa","os reinos registram a autenticacao e concedem salvo-conduto ao grupo","mensagem encantada falsificada","rota de retirada e provisoes para a fronteira"),
            make_frame("fantasy",5,"druida","clareira dos antigos","a clareira deixa de responder ao ciclo das estacoes","um artefato deslocado interrompe o equilibrio do bosque","artefato do ciclo sazonal","localizar o artefato e devolver sua energia ao ponto de origem","as trilhas e fontes do bosque podem se tornar inacessiveis","criaturas evitam a clareira e os rastros terminam junto a um riacho subterraneo","os guardioes oferecem uma semente rara apos confirmarem o equilibrio","espirito da clareira","abrigo na clareira e provisoes para o grupo"),
            make_frame("fantasy",6,"caçadora de criaturas","ponte das lanternas","uma criatura cruza a ponte durante a feira da lua","o rastro leva a um acampamento ocupado por viajantes","criatura que ameaca a ponte","conter a ameaca e manter livre a rota de evacuacao","os viajantes ficam isolados entre as duas margens","a criatura reage ao som e a ponte nao suporta muitas pessoas ao mesmo tempo","os viajantes oferecem passagem segura e informacoes sobre a criatura","criatura da feira da lua","rota de evacuacao e refugio para os viajantes"),
            make_frame("fantasy",7,"conselheira do reino","sala do conselho","tres casas disputam a guarda de uma reliquia","cada casa apresenta uma promessa diferente sobre o destino da reliquia","acordo de custodia da reliquia","negociar uma custodia verificavel sem favorecer uma das casas","a reliquia pode ser removida durante o impasse","as casas recusam qualquer termo sem uma testemunha independente","as casas registram o acordo e permitem consulta supervisionada a reliquia","custodia da reliquia em disputa","alimento, descanso e passagem segura para os representantes"),
            make_frame("fantasy",8,"exploradora arcana","labirinto de vidro","um caminho novo aparece entre duas torres","os reflexos repetem sinais e escondem a saida correta","rota entre as torres","mapear o caminho e registrar referencias que possam ser verificadas","a equipe pode ficar presa quando o portal mudar","cada reflexo mostra uma direcao diferente e o portal fecha ao amanhecer","a guilda reconhece o mapa e concede acesso a novas rotas","guardiao de vidro","rota mapeada e ponto seguro para descanso"),
        ],
    },
    {
        "id": "quest_medieval", "label": "Medieval",
        "aliases": ["medieval", "idade media", "mundo medieval", "feudal"],
        "roles": ["cavaleira", "escrivao do castelo", "mensageira da corte", "mestre de oficio", "capitao da guarda", "representante da aldeia"],
        "places": ["castelo fronteirico", "vila murada", "ponte de pedra", "feira do condado"],
        "objects": ["registro de impostos", "carta selada", "planta das muralhas", "carro de graos", "acordo de fronteira"],
        "events": ["reuniao dos vassalos", "abertura da feira do condado", "troca da guarda", "vistoria das muralhas"],
        "risks": ["dois senhores reivindicam a mesma ponte", "um registro de tributos desapareceu", "a estrada ficou bloqueada antes da colheita", "uma ordem da corte chegou sem selo"],
        "story_frames": [
            make_frame("medieval",1,"escrivao do castelo","castelo fronteirico","a troca da guarda coincide com a chegada de uma carta selada","a carta nao possui o selo que confirma a ordem da corte","carta da corte autenticada","verificar a origem da ordem antes de movimentar a guarda","uma patrulha pode abandonar a fronteira sem autorizacao","os mensageiros chegaram por estradas diferentes e os registros de passagem estao incompletos","a corte registra a verificacao e oferece apoio aos mensageiros","ordem de mobilizacao nao confirmada","abrigo na vila e provisoes para a patrulha"),
            make_frame("medieval",2,"representante da aldeia","ponte de pedra","dois condados cobram pedagio pela mesma ponte","cada condado apresenta um mapa de limites diferente","direito de passagem na ponte","mediar os limites e registrar uma regra de passagem aceita","o comercio entre as aldeias pode parar","os mapas foram copiados em escalas diferentes e nenhum deles marca o vau","os condados ratificam a regra e garantem passagem ao grupo","guarda de um dos condados","rota secundaria e abrigo para os viajantes"),
            make_frame("medieval",3,"mestre de oficio","feira do condado","as carrocas de graos nao chegam antes da feira","o bloqueio da estrada impede confirmar onde a carga parou","carga de graos da feira","localizar a carga e abrir uma rota segura para o transporte","a vila pode perder o abastecimento da semana","a ponte secundaria suporta apenas uma carroca por vez","os comerciantes liberam suprimentos apos a entrega ser confirmada","grupo armado bloqueando a estrada","carga de graos e abrigo na vila"),
            make_frame("medieval",4,"cavaleira","muralha da vila","um posto de vigia deixa de enviar sinais","a muralha apresenta uma fissura e a sentinela nao retornou","sentinela e trecho da muralha","encontrar a sentinela e verificar a fissura antes da proxima ronda","a vila fica sem alerta na fronteira","a escada de acesso foi danificada e os sinais de fumaça estao incompletos","a guarda registra a vistoria e fornece equipamento de manutencao","patrulha hostil na muralha","abrigo na vila e rota protegida ate o posto"),
            make_frame("medieval",5,"mensageira da corte","estrada real","uma mensagem de paz chega depois de uma disputa territorial","as duas copias da carta descrevem limites diferentes","termos da carta de fronteira","comparar os registros e identificar a versao confirmada pela corte","os vassalos podem mobilizar seus homens por engano","o arquivo da corte esta fechado durante a troca dos escribas","os representantes registram a versao autentica e suspendem a disputa","guarda da fronteira em alerta","escolta e provisoes para o retorno"),
            make_frame("medieval",6,"capitao da guarda","portao norte","um grupo armado avanca em direcao ao portao","o portao esta parcialmente travado e a guarnicao esta dispersa","avanco contra o portao norte","conter o avanco e manter uma rota de retirada aberta","a vila fica vulneravel caso o portao ceda","a guarnicao nao pode abandonar as muralhas sem coordenacao","a vila oferece abrigo e registra a defesa bem-sucedida","grupo armado em avanco","rota de retirada e abrigo dentro da vila"),
            make_frame("medieval",7,"representante da aldeia","celeiro comunal","o registro da colheita indica reservas diferentes das existentes","as medidas usadas por duas aldeias nao correspondem","registro da colheita compartilhada","investigar a divergencia e revisar o inventario com testemunhas","a distribuicao de graos pode ser interrompida","parte dos sacos esta lacrada e o escrivao que fez a contagem viajou","as aldeias aprovam o inventario revisto e liberam a distribuicao","roubo de uma parcela da colheita","estoque de graos e local seguro para a comunidade"),
            make_frame("medieval",8,"mestre de oficio","forja do condado","a forja para durante a preparacao dos reparos da ponte","o fornecimento de carvao foi desviado para outro senhorio","fornecimento de carvao da forja","negociar uma entrega registrada antes que a ponte fique inutilizavel","a feira e as rotas de abastecimento permanecem bloqueadas","os fornecedores discordam sobre a prioridade da carga","os senhorios firmam um acordo e reabrem a rota comercial","disputa pelo fornecimento de carvao","carvao e local de descanso para as equipes"),
        ],
    },
    {
        "id": "quest_science_fiction", "label": "Ficção científica",
        "aliases": ["ficcao cientifica", "ficcao-cientifica", "sci-fi", "ciencia ficcao", "ficcao espacial"],
        "roles": ["astrobiologa", "piloto de expedicao", "geologa planetaria", "oficial de comunicacoes", "diplomata de contato", "tecnica de suporte vital"],
        "places": ["orbita de um planeta oceanico", "laboratorio de xenobiologia", "sonda de superficie", "estacao de pesquisa interplanetaria"],
        "objects": ["amostra mineral", "registro de transmissao", "mapa de anomalia", "sonda de levantamento", "protocolo de contato"],
        "events": ["janela de retorno orbital", "coleta de amostras", "primeiro contato cientifico", "observacao de uma anomalia cosmica"],
        "risks": ["a amostra apresenta composicao inesperada", "a sonda perdeu contato", "uma transmissao se repete com atraso variavel", "a janela de retorno foi reduzida"],
        "story_frames": [
            make_frame("scifi",1,"astrobiologa","laboratorio de xenobiologia","uma amostra muda de temperatura sem fonte externa identificada","duas equipes obtiveram leituras incompativeis da mesma amostra","origem da variacao termica da amostra","repetir as medicoes em condicoes controladas e registrar os resultados","a equipe pode contaminar o unico material disponivel","o sensor reserva possui calibracao diferente e o isolamento limita os testes","o instituto registra os dados validados e autoriza uma nova expedicao","risco biologico desconhecido","modulo isolado e suprimentos de suporte vital"),
            make_frame("scifi",2,"piloto de expedicao","orbita de um planeta oceanico","a sonda de superficie deixa de responder durante o mapeamento","o ultimo sinal indica uma corrente sob a camada de gelo","sonda de levantamento","localizar a sonda e recuperar coordenadas verificaveis","a equipe perde a janela segura de retorno","a comunicacao apresenta atraso e a sonda usa uma frequencia de contingencia","a equipe recebe prioridade de lancamento para a proxima coleta","drone autonomo fora de controle","sonda recuperada e rota segura ate a orbita"),
            make_frame("scifi",3,"geologa planetaria","sonda de superficie","um tremor altera a superficie na zona de coleta","as marcacoes geologicas foram deslocadas pelo movimento do terreno","rota de acesso a zona de coleta","remapear a rota e identificar uma area estavel para amostragem","a equipe pode ficar isolada quando a sonda retornar","o radar e a camera produzem mapas com escalas diferentes","o centro de pesquisa compartilha os dados e garante o retorno da equipe","falha geologica em progressao","zona de abrigo e reserva de oxigenio"),
            make_frame("scifi",4,"oficial de comunicacoes","estacao de pesquisa interplanetaria","uma transmissao repete uma sequencia que nao consta no protocolo","o sinal muda de origem quando as antenas sao alternadas","origem da transmissao repetida","comparar as capturas e determinar se o sinal vem da sonda ou do ambiente","uma resposta enviada pode interferir na coleta cientifica","o atraso orbital impede repetir a observacao no mesmo alinhamento","a equipe recebe acesso ao arquivo de sinais e apresenta um relatorio verificado","interferencia de origem desconhecida","canal de comunicacao de emergencia e abrigo pressurizado"),
            make_frame("scifi",5,"diplomata de contato","posto de observacao orbital","uma civilizacao envia dois protocolos de contato diferentes","uma traducao automatica altera o significado de um gesto de saudacao","protocolo de contato intercivilizacional","verificar o significado do sinal com observacoes independentes","uma resposta prematura pode encerrar a comunicacao","o arquivo linguistico e incompleto e cada equipe interpreta um simbolo de modo distinto","as delegacoes registram um protocolo de contato revisado","resposta defensiva de uma nave desconhecida","canal de comunicacao seguro e local de espera"),
            make_frame("scifi",6,"tecnica de suporte vital","modulo de pesquisa","o filtro de suporte vital perde eficiencia durante a volta","uma microfissura causa leituras diferentes nos sensores de pressao","estabilidade do suporte vital","localizar a falha e preservar uma rota de retorno com pressao segura","a equipe pode ficar sem tempo para concluir a manutencao","o filtro reserva esta fora de especificacao e a energia precisa ser racionada","a equipe de bordo restaura a margem de seguranca e registra o reparo","despressurizacao progressiva","modulo de suporte vital e rota de evacuacao"),
            make_frame("scifi",7,"astrobiologa","plataforma de coleta","uma forma de vida microscopica surge em duas amostras isoladas","um recipiente pode ter sido exposto durante o transporte","origem da contaminacao das amostras","comparar lacres e registros antes de classificar o organismo","um descarte prematuro destruiria os dados da expedicao","os horarios de abertura foram registrados em fusos de nave diferentes","o laboratorio valida a cadeia de custodia e financia nova analise","contaminacao biologica possivel","recipientes selados e zona de isolamento"),
            make_frame("scifi",8,"piloto de expedicao","doca orbital","a janela de acoplamento encurta apos uma anomalia magnetica","as coordenadas enviadas pela sonda divergem do mapa estelar","rota de acoplamento","recalcular a trajetoria usando duas fontes de navegacao independentes","a nave pode perder a janela de retorno","um sensor foi afetado pela anomalia e a segunda antena tem alcance limitado","o centro de controle confirma o acoplamento e concede prioridade de doca","campo magnetico instavel","trajetoria reserva e modulo pressurizado"),
        ],
    },
    {
        "id": "quest_futurist", "label": "Futurista",
        "aliases": ["futurista", "cyberpunk", "futuro tecnologico", "sociedade cyberpunk"],
        "roles": ["analista de seguranca digital", "tecnica de proteses", "organizadora comunitaria", "auditora de algoritmos", "mensageiro de rede", "mediadora de distrito"],
        "places": ["distrito de megatorres", "clinica de cibernetica", "centro de dados urbano", "mercado de interfaces"],
        "objects": ["registro de acesso", "protocolo de identidade", "mapa da rede municipal", "modulo cibernetico", "contrato de dados"],
        "events": ["auditoria de algoritmo urbano", "apagao de um distrito", "atualizacao de proteses conectadas", "votacao de uma cooperativa digital"],
        "risks": ["o sistema de identidade bloqueia moradores", "uma megacorporacao altera o contrato de dados", "o mapa da rede foi substituido", "um algoritmo distribui recursos de modo desigual"],
        "story_frames": [
            make_frame("futurist",1,"auditora de algoritmos","centro de dados urbano","a distribuicao automatica de energia muda antes da auditoria","os registros de acesso foram substituidos por copias sem assinatura","origem da alteracao no algoritmo de energia","comparar logs independentes e restaurar um historico verificavel","um distrito pode perder energia durante a verificacao","a megacorporacao controla um dos servidores e exige autorizacao para liberar os dados","a cooperativa registra a auditoria e oferece acesso publico aos resultados","bloqueio remoto de servidores","energia de reserva e espaco seguro no distrito"),
            make_frame("futurist",2,"tecnica de proteses","clinica de cibernetica","uma atualizacao interrompe a calibracao de varias proteses","os dispositivos foram associados a perfis de usuario incorretos","calibracao dos modulos ciberneticos","restaurar o perfil correto e verificar cada dispositivo com seus usuarios","as pessoas afetadas podem perder mobilidade durante a manutencao","a versao de seguranca esta armazenada em um servidor corporativo restrito","a clinica reconhece o trabalho e disponibiliza suporte tecnico comunitario","rotina automatizada de bloqueio","modulos de mobilidade e abrigo da clinica"),
            make_frame("futurist",3,"mensageiro de rede","distrito de megatorres","a identidade digital de um grupo deixa de ser reconhecida nos portoes","o sistema registra acessos em dois distritos ao mesmo tempo","origem do bloqueio de identidade","comparar os registros e restaurar o acesso sem expor os dados pessoais","o grupo pode ficar separado dos servicos essenciais","o terminal local apaga os dados apos tentativas repetidas","os moradores aprovam uma chave comunitaria e registram a correcao","drones de vigilancia privada","ponto de acesso comunitario e energia de reserva"),
            make_frame("futurist",4,"organizadora comunitaria","mercado de interfaces","dois bairros recebem versoes diferentes do contrato de dados","uma clausula automatica alterou os termos sem aviso aos usuarios","termos do contrato de dados","negociar uma versao transparente com representantes dos dois bairros","os servicos do mercado podem ser suspensos durante a disputa","a megacorporacao aceita conversar apenas com representantes autenticados","os bairros aprovam termos revisados e mantem o acesso aos servicos","bloqueio corporativo de interfaces","rede comunitaria e ponto de acesso seguro"),
            make_frame("futurist",5,"analista de seguranca digital","torre de comunicacoes","o mapa da rede municipal mostra repetidores que nao existem","a camada de realidade aumentada mistura dados de duas zonas","origem do mapa de rede adulterado","verificar as coordenadas em terminais independentes e publicar um mapa validado","equipes de emergencia podem seguir rotas inexistentes","os repetidores reais estao em uma zona com sinal intermitente","a cidade registra o mapa validado e libera acesso ao arquivo tecnico","drone de vigilancia autonomo","mapa offline e ponto de encontro protegido"),
            make_frame("futurist",6,"mediadora de distrito","sala da cooperativa digital","uma votacao automatizada encerra antes do horario previsto","o registro de participacao nao corresponde aos comprovantes dos moradores","resultado verificavel da votacao","apurar a divergencia com auditoria independente e publicar a contagem","uma decisao sobre servicos pode ser aplicada sem consentimento valido","parte dos comprovantes esta em carteiras digitais sem acesso a rede","a cooperativa reabre a votacao e concede voz aos bairros afetados","bloqueio de rede no distrito","terminal local e canal comunitario de emergencia"),
            make_frame("futurist",7,"tecnica de proteses","oficina de cibernetica","um modulo de assistencia envia comandos fora de sequencia","a atualizacao automatica nao foi testada com o modelo de proteses local","rotina de seguranca do modulo cibernetico","isolar a rotina e verificar a calibracao em ambiente de teste","os dispositivos conectados podem interromper movimentos","a oficina tem apenas uma bancada isolada e o fornecedor retém a chave de teste","a cooperativa financia a correcao e libera uma rotina auditavel","modulo automatizado instavel","bancada isolada e modulos de energia"),
            make_frame("futurist",8,"organizadora comunitaria","distrito de megatorres","um apagao interrompe os paineis de orientacao do distrito","as equipes de rua receberam rotas diferentes do mapa central","rota de evacuacao do distrito","coordenar uma rota verificavel e manter os servicos comunitarios acessiveis","moradores podem se dispersar sem informacao confiavel","a rede principal caiu e os paineis locais possuem carga limitada","os moradores aprovam um protocolo de rede comunitaria e reconhecem a equipe","drone de vigilancia bloqueando a passagem","rota sinalizada e refugio comunitario"),
        ],
    },
]

SURVIVAL_TARGETS = {
    "quest_fantasy": ["a rota entre as aldeias", "a trilha de retorno", "as ervas de cura", "as provisões da fronteira", "a fonte do bosque", "a rota de evacuação", "o abrigo dos representantes", "as referências do mapa"],
    "quest_medieval": ["o abrigo na vila", "a ponte de pedra", "a carga de grãos", "o posto de vigia", "a estrada real", "a rota de retirada", "as reservas de grãos", "o carvão da forja"],
    "quest_science_fiction": ["o módulo de isolamento", "a sonda de levantamento", "a rota de retorno", "o canal de emergência", "o protocolo de contato", "o suporte vital", "a zona de isolamento", "a trajetória de retorno"],
    "quest_futurist": ["a energia de reserva", "os módulos de mobilidade", "o acesso comunitário", "os serviços do mercado", "o mapa offline", "os comprovantes da votação", "os módulos cibernéticos", "a rota de evacuação"],
}

ACCENTS = {
    "nao": "não", "magico": "mágico", "magica": "mágica", "magicos": "mágicos",
    "guardiao": "guardião", "guardioes": "guardiões", "protecao": "proteção",
    "reliquia": "relíquia", "reliquias": "relíquias", "vigilia": "vigília",
    "simbolos": "símbolos", "maldicao": "maldição", "equilibrio": "equilíbrio",
    "herbario": "herbário", "remedios": "remédios", "ameaca": "ameaça",
    "fumaca": "fumaça", "area": "área", "coordenacao": "coordenação",
    "verificaveis": "verificáveis", "incompativeis": "incompatíveis",
    "variacao": "variação", "medicoes": "medições", "unico": "único",
    "unica": "única", "comunicacao": "comunicação", "comunicacoes": "comunicações",
    "eficiencia": "eficiência", "pressao": "pressão", "observacao": "observação",
    "observacoes": "observações", "geologica": "geológica", "marcacoes": "marcações",
    "oxigenio": "oxigênio", "frequencia": "frequência", "origem": "origem",
    "intermediaria": "intermediária", "intermediario": "intermediário",
    "seguranca": "segurança", "identificacao": "identificação", "interrupcao": "interrupção",
    "exposicao": "exposição", "contaminacao": "contaminação", "astronomica": "astronômica",
    "cientifica": "científica", "cientifico": "científico", "geologa": "geóloga",
    "astrobiologa": "astrobiológica", "biologa": "bióloga", "tecnica": "técnica",
    "tecnico": "técnico", "modulo": "módulo", "modulos": "módulos", "orbita": "órbita",
    "interplanetaria": "interplanetária", "composicao": "composição",
    "informacao": "informação", "distribuicao": "distribuição", "automatica": "automática",
    "alteracao": "alteração", "historico": "histórico", "proteses": "próteses",
    "analise": "análise", "comunitaria": "comunitária", "emergencia": "emergência",
    "representacao": "representação", "condicoes": "condições", "funcao": "função",
    "proxima": "próxima", "proximo": "próximo", "possivel": "possível",
    "comeca": "começa", "estao": "estão", "laboratorio": "laboratório",
    "classificacao": "classificação", "corporacao": "corporação", "autorizacao": "autorização",
    "decisao": "decisão", "participacao": "participação", "eleicoes": "eleições",
    "automacao": "automação", "organizacao": "organização", "operacao": "operação",
    "comunicacoes": "comunicações", "territorio": "território", "direcao": "direção",
    "suspensao": "suspensão", "reuniao": "reunião", "reunioes": "reuniões",
    "vigilancia": "vigilância", "distribuicao": "distribuição", "autorizacao": "autorização",
    "criticas": "críticas", "versao": "versão", "versoes": "versões",
    "relatorio": "relatório", "tecnologica": "tecnológica", "tecnologia": "tecnologia",
    "provisorio": "provisório", "periodo": "período", "inicio": "início",
    "horario": "horário", "horarios": "horários", "publico": "público",
    "publica": "pública", "publico": "público", "ultimos": "últimos",
    "saida": "saída", "retirada": "retirada", "apos": "após", "ate": "até",
    "possui": "possui", "copia": "cópia", "copias": "cópias", "area": "área",
    "nao": "não", "nucleo": "núcleo", "memoria": "memória", "codigo": "código",
    "rapido": "rápido", "rapida": "rápida", "periodica": "periódica",
    "estacao": "estação", "transmissao": "transmissão", "sequencia": "sequência",
    "sao": "são", "especies": "espécies", "anotacoes": "anotações",
    "verificacao": "verificação", "portoes": "portões", "correcao": "correção",
    "condicao": "condição", "missao": "missão", "conclusao": "conclusão",
    "superficie": "superfície", "amostra": "amostra", "espaco": "espaço",
    "expedicao": "expedição", "trajetoria": "trajetória", "camara": "câmara",
    "aldeias": "aldeias", "perigosa": "perigosa", "utilizacao": "utilização",
    "automovel": "automóvel", "informacao": "informação", "relacao": "relação",
}


def accentize(value):
    if isinstance(value, str):
        for plain, accented in ACCENTS.items():
            value = re.sub(rf"(?<!\w){plain}(?!\w)", accented, value, flags=re.IGNORECASE)
        return value
    if isinstance(value, list):
        return [accentize(item) for item in value]
    if isinstance(value, dict):
        return {key: accentize(item) for key, item in value.items()}
    return value


def main() -> None:
    payload = json.loads(PATH.read_text(encoding="utf-8"))
    positions = {domain["id"]: index for index, domain in enumerate(payload["domains"])}
    for domain in DOMAINS:
        for frame, survival_target in zip(domain["story_frames"], SURVIVAL_TARGETS[domain["id"]]):
            frame["survival_target"] = survival_target
        clean = accentize(domain)
        if clean["id"] in positions:
            payload["domains"][positions[clean["id"]]] = clean
        else:
            positions[clean["id"]] = len(payload["domains"])
            payload["domains"].append(clean)
    PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"official_profiles": [d["id"] for d in payload["domains"] if d["id"].startswith("quest_")]},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
