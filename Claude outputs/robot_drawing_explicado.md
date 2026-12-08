# Robot drawing explicado (bem simples)

## A ideia toda

Imagina que o Thymio é um carrinho **cego** com uma caneta no meio. Sozinho, ele não sabe onde está.

Por cima da mesa há uma câmara (a Canon) que vê tudo, como um pássaro lá em cima. Ela vê uns quadradinhos especiais (marcadores ArUco): 4 nos cantos do papel e 1 em cima do robô. O computador olha para a foto, descobre onde está a caneta e diz ao robô "vira um bocadinho para a esquerda, anda". Isto repete-se muitas vezes por segundo, até a palavra estar escrita.

O caminho completo:

1. Palavra escrita à mão → traços (as linhas que a caneta tem de fazer). Isto vem do M2 (Milestone 2, o `vectorize.py`).
2. `planner.py` põe os traços no papel, no tamanho certo e por uma boa ordem.
3. `tracker.py` vê na foto onde está a caneta.
4. `control.py` decide para onde o robô deve andar.
5. `robot.py` manda a ordem às rodas.
6. `evaluate.py` mede no fim se o desenho ficou bem.

## Palavras que aparecem muito

- **Traço (stroke)**: uma linha feita sem levantar a caneta. É uma lista de pontos (x, y) em mm (milímetros).
- **Pose**: onde está a caneta (x, y) e para onde o robô está virado (ângulo theta).
- **Marcador ArUco**: quadrado preto e branco, parecido com um código QR (Quick Response) mas mais simples. O OpenCV (biblioteca de visão por computador) encontra-o sozinho e dá os seus 4 cantos, por isso também sabemos para onde ele está virado.
- **Homografia**: um "tradutor" que transforma um ponto da foto (em píxeis) num ponto do papel (em mm).
- **Unidades do Thymio**: o robô não percebe mm/s. Percebe números de -500 a 500 para cada roda. `MM_S_PER_UNIT` diz quantos mm/s vale cada número.
- **v e w**: v é a velocidade para a frente (mm/s), w é a velocidade de rodar (radianos por segundo).

## Os números importantes (config.py)

O `config.py` não tem métodos. É só a caixa dos números. O `calibration.json` substitui alguns deles pelos valores medidos com o robô verdadeiro.

| Número | O que é |
|---|---|
| `PAPER_W`, `PAPER_H` | distância entre os centros dos marcadores dos cantos (560 x 370 mm) |
| `CORNER_IDS`, `ROBOT_ID` | números dos marcadores: cantos 0, 1, 2, 3 e robô 10 |
| `MARKER_HEIGHT_MM` | o marcador do robô está 40 mm acima do papel |
| `PEN_OFFSET_MM` | onde está a caneta em relação ao centro do marcador |
| `HEADING_OFFSET_DEG` | correção se o marcador foi colado torto |
| `CAMERA_HEIGHT_MM` | altura da câmara (1200 mm) |
| `CAMERA_LATENCY_S` | atraso da câmara (0,32 s entre tirar a foto e o computador a ter) |
| `MAX_LOST_FRAMES` | quantas fotos seguidas sem ver o robô antes de parar (5) |
| `WHEEL_BASE_MM` | distância entre as rodas |
| `V_DRAW`, `V_TRAVEL` | velocidade a desenhar (25 mm/s) e a viajar sem caneta (45 mm/s) |
| `K_HEADING`, `K_CROSS`, `K_ROTATE` | "força" das correções de direção |
| `ROTATE_START_DEG` | se o erro de direção passa 22°, o robô para e roda no sítio |
| `ROTATE_DONE_DEG` | ... até o erro ficar abaixo de 5° |
| `PRE_DIST` | o robô chega a cada traço vindo de 15 mm antes, em linha reta |
| `POS_TOL` | erro aceite no início de um traço (4 mm) |
| `TEXT_MAX_WIDTH_MM` | a palavra pode ter até 32 cm de largura |
| `MIN_POINT_SPACING` | pontos mais perto do que 3 mm são juntados |
| `MERGE_GAP_MM` | traços que quase se tocam (2,5 mm) viram um só |

## Ficheiro a ficheiro

### common.py (ferramentas pequenas usadas por todos)

- `Pose`: uma caixinha com x, y, theta e a hora da foto. `xy()` devolve só (x, y).
- `aruco_marker_image`: desenha a imagem de um marcador. Funciona com OpenCV novo e antigo.
- `wrap`: põe um ângulo entre -180° e 180°. Virar 350° para a esquerda é o mesmo que 10° para a direita, e o `wrap` escolhe sempre o caminho curto.
- `clamp`: "não passes dos limites". `clamp(700, -500, 500)` dá 500.
- `load_settings`: lê os números do `config.py` e, se existir `calibration.json`, troca-os pelos medidos.

### markers.py (imprimir os marcadores)

- `font`: escolhe a letra para escrever nas etiquetas.
- `marker_tile`: faz um "azulejo" com o marcador, uma margem branca (o detetor precisa dela), o nome e uma seta a dizer onde é a frente.
- `main`: põe os 4 marcadores dos cantos e o do robô numa folha A4, mais uma linha de 100 mm para confirmar que a impressora não encolheu a folha. Grava PDF (Portable Document Format) e PNG (Portable Network Graphics).

### session.py (abrir a câmara e o robô)

- `DryRunRobot`: um robô de faz de conta. Não mexe nada, só guarda os números das rodas para os mostrar no ecrã. Serve para testar sem o Thymio (`--no-robot`).
- `camera_names`: em Windows, pede a lista dos nomes das câmaras (precisa do `pygrabber`).
- `parse_camera`: percebe o que escreveste em `--camera`. Pode ser um número (`1`), um sistema e número (`msmf:1`), parte do nome (`EOS`) ou um vídeo gravado.
- `frame_is_black`: diz se a imagem é preta (a Canon manda imagens pretas enquanto está a arrancar).
- `_read_until_picture`: fica a ler imagens até chegar uma que não seja preta, ou até acabar o tempo.
- `probe_camera`: abre a câmara e espera por uma imagem a sério. Se a imagem for pequena, tenta 1280x720; se isso a deixar preta, volta atrás.
- `Camera.__init__`: abre a câmara (tenta 2 vezes, espera até 45 s) e explica o que fazer se falhar. Põe o buffer a 1 para as fotos chegarem mais frescas.
- `Camera.read`: devolve a hora e a foto. Com um vídeo, espera 1/30 s para andar à velocidade normal.
- `Camera.release`: fecha a câmara.
- `Session.__init__`: junta tudo: câmara, robô (verdadeiro ou de faz de conta) e o tracker.
- `Session.tick`: tira a próxima foto (e desvira-a se a câmara estiver em modo espelho).
- `Session.now`: que horas são agora.
- `Session.latency`: o atraso da câmara (0,32 s).
- `Session.show`: mostra a imagem na janela e, de 3 em 3 fotos, grava-a no vídeo `run.mp4`. Devolve a tecla carregada.
- `Session.lock_paper`: olha para os 4 cantos durante um bocado até ter pelo menos 15 medições de cada um, e depois fixa o papel. Nos primeiros 3 s também testa se a imagem vem ao espelho (se vier, nenhum marcador é encontrado, mas ao virar a imagem já são).
- `Session.close`: para o robô, fecha o vídeo, a câmara e as janelas.
- `put_text`: escurece uma faixa da imagem e escreve texto branco por cima, para se ler bem.

### tracker.py (os olhos: onde está a caneta?)

- `_make_detector`: prepara o detetor de marcadores ArUco, com afinação dos cantos ao subpíxel (mais precisão do que um píxel).
- `Tracker.__init__`: guarda os números e prepara listas vazias para as medições dos cantos.
- `detect`: encontra os marcadores na foto e devolve, para cada número, os seus 4 cantos.
- `corner_positions`: onde é que cada canto está no papel em mm. Canto 0 = (0, 0), canto 1 = (560, 0), e assim.
- `add_paper_sample`: guarda o centro de cada canto que se vê nesta foto.
- `paper_ready`: já temos 15 medições de cada canto?
- `lock_paper`: faz a homografia (o tradutor foto → papel) com a **mediana** das medições. A mediana ignora as medições estranhas. Depois disso o tradutor fica **trancado**: se o robô tapar um canto mais tarde, não faz mal, porque a câmara não se mexe.
- `_locate_camera`: descobre onde a câmara está mesmo (posição e altura), usando os 4 cantos e o `solvePnP` do OpenCV. Precisamos disto para a correção de paralaxe (ver perguntas).
- `to_paper`: ponto da foto → ponto do papel.
- `to_image`: ponto do papel → ponto da foto (o tradutor ao contrário).
- `marker_on_paper`: põe os cantos do marcador do robô no papel, corrige a paralaxe, e devolve o centro e o ângulo da "seta para cima" do marcador.
- `robot_pose`: a partir do centro e do ângulo do marcador, calcula onde está a **caneta** (soma o `PEN_OFFSET_MM` rodado pelo ângulo). Se não vir o marcador, conta mais uma foto perdida.
- `visible_region`: desenha no papel a zona onde o marcador do robô ainda aparece na foto (a borda da imagem passada para mm).
- `rectify`: transforma a foto numa "digitalização" do papel vista de cima, direitinha.
- `draw_overlay`: desenha por cima da foto: os marcadores, o retângulo do papel, os traços (vermelho = falta, verde = feito) e uma seta rosa com a pose do robô.

### planner.py (preparar o desenho)

- `load_paths_json`: lê os traços do ficheiro `paths.json` feito pelo M2.
- `strokes_from_image`: chama o `vectorize.py` do M2 para transformar uma foto em traços.
- `text_image`: escreve uma palavra com uma letra tipo manuscrita. Serve para testar sem escrever à mão (`--text Ola`).
- `_length`: comprimento de um traço (soma dos bocadinhos).
- `fit_to_paper`: aumenta ou diminui a palavra (sem a esticar) para caber no papel, até 32 cm de largura, e põe-na no meio.
- `thin_points`: tira pontos muito juntos. Fica só com pontos com pelo menos 3 mm entre eles. O primeiro e o último ficam sempre.
- `merge_touching`: se um traço acaba onde o seguinte começa (menos de 2,5 mm), junta-os. Assim há menos trocas de caneta.
- `order_from`: escolhe a ordem dos traços. A partir de onde o robô está, vai sempre para o traço mais perto (por qualquer uma das pontas, e se for preciso desenha-o ao contrário).
- `_build`: faz tudo por ordem: ordenar, juntar, transformar traços minúsculos em pontos (o ponto do "i") e tirar pontos a mais.
- `_pen_positions`: lista de todos os sítios por onde a caneta vai passar, incluindo os pontos de aproximação.
- `fits_view`: confirma que a câmara vê sempre o marcador do robô: (1) o marcador nunca sai da imagem, seja qual for a direção do robô, e (2) visto pela câmara, o marcador do robô nunca fica por cima de um marcador de canto (colados, nenhum dos dois é reconhecido).
- `make_plan`: faz o plano. Se o `fits_view` disser que não cabe, encolhe a palavra 5% de cada vez (no máximo até 30%) e avisa.
- `describe`: escreve um resumo: quantos traços, quanto desenha e quanto viaja sem caneta.

### control.py (o cérebro: para onde ir?)

- `predict`: a foto tem 0,32 s de atraso. Esta função imagina onde o robô está **agora**, empurrando a pose para a frente com a última ordem dada.
- `SegmentFollower`: sabe seguir **uma** linha reta, de A até B.
  - `reset`: esquece se estava a rodar.
  - `rotate_to`: roda no sítio até ficar virado para o ângulo pedido (erro menor que 5°). Nunca roda mais devagar que `W_MIN`, porque abaixo disso o Thymio quase não se mexe.
  - `step`: o coração do controlo. Calcula quanto já andou na linha (`along`) e quanto está fora dela para o lado (`cross`). Escolhe a direção certa: a direção da linha, mais uma correção para voltar para cima dela. Se o erro for maior que 22°, para e roda no sítio. Senão, anda para a frente e vira um bocadinho. Abranda perto do fim e quando está mal virado.
- `_turn_angle`: quanto é que o caminho vira num ponto (o ângulo entre dois bocadinhos seguidos).
- `Executor`: o "chefe" de uma palavra inteira. Funciona como um jogo de etapas:

```
WAIT_START → TRAVEL → APPROACH → ALIGN → WAIT_PEN_DOWN → DRAW → WAIT_PEN_UP
                ↑                                                   │
                └───────────── próximo traço ───────────────────────┘
                                                      (no fim) → DONE
```

  - `WAIT_START`: espera pelo ESPAÇO (ou botão do robô).
  - `TRAVEL`: vai sem caneta até um ponto 15 mm **antes** do início do traço.
  - `APPROACH`: entra em linha reta até ao início. Se falhar por mais de 4 mm, volta atrás e tenta outra vez (no máximo 2 vezes).
  - `ALIGN`: roda no sítio para ficar virado para onde o traço vai.
  - `WAIT_PEN_DOWN`: espera que ponhas a caneta e carregues no ESPAÇO.
  - `DRAW`: desenha o traço bocadinho a bocadinho.
  - `WAIT_PEN_UP`: espera que tires a caneta.
  - `stroke`: o traço em que vamos.
  - `_go`: muda de etapa e escreve no ecrã os momentos importantes.
  - `message`: a frase que aparece no ecrã para cada etapa.
  - `_first_dir`: para onde vai o início do traço (ignora pontos a menos de 2 mm). Num ponto (o do "i") não há direção.
  - `_pre_point`: o ponto 15 mm antes do início do traço.
  - `_next_after_travel`: depois de viajar, se for um ponto vai logo alinhar, senão faz a aproximação.
  - `step`: em cada foto, faz o que a etapa atual manda e devolve v e w.

### robot.py (as mãos: mexer as rodas)

- `RobotBase.wheel_units`: transforma v e w em números para as rodas. Roda esquerda = v - w x metade da distância entre rodas; roda direita = v + w x metade. Se um número passar de 300, diminui **os dois** na mesma proporção, para a curva ficar com a mesma forma (só mais lenta).
- `set_velocity`: guarda a ordem (o `predict` e a marcha atrás de quando se perde precisam dela) e manda-a às rodas.
- `stop`: rodas a 0.
- `set_wheels`, `set_led`, `button_pressed`, `close`: cada tipo de robô faz isto à sua maneira.
- `ThymioRobot.__init__`: liga-se ao Thymio pelo tdmclient (Thymio Device Manager client). Precisa do Thymio Suite aberto. Espera até 15 s pelo robô e "tranca-o" para mais ninguém lhe mandar ordens.
- `ThymioRobot.set_wheels`: manda as velocidades, mas **sem encher o rádio**: não manda se for igual à anterior, se a mudança for minúscula (2 unidades) ou se passou menos de 0,1 s desde a última. Uma ordem de parar passa sempre.
- `set_led`: muda a cor da luz de cima.
- `button_pressed`: diz "sim" uma única vez quando carregas num botão (não fica a dizer sim enquanto o dedo está lá).
- `close`: para os motores, apaga a luz e destranca o robô.

### run.py (o programa principal)

- `capture_word`: abre a câmara do computador com uma caixa verde. Pões a palavra na caixa e carregas no ESPAÇO.
- `get_strokes`: arranja os traços: de um `paths.json`, de uma palavra escrita pelo computador, de uma foto ou da câmara.
- `parse_args`: lê as opções da linha de comandos.
- `main`: faz tudo por ordem:
  1. lê a calibração e abre a câmara e o robô **primeiro** (se falharem, falham logo, antes de escreveres a palavra);
  2. arranja os traços;
  3. fixa o papel;
  4. vê onde o robô está e faz o plano a partir daí (grava `plan.json`);
  5. o ciclo: foto → pose → previsão → `Executor.step` → rodas. Teclas: ESPAÇO confirma, `p` pausa, `q` sai. A luz do robô muda de cor com a etapa (azul a viajar, verde à espera da caneta, amarelo a desenhar, vermelho para tirar a caneta);
  6. se o robô se perder (mais de 5 fotos sem o ver): para, e durante 0,5 s faz marcha atrás do último movimento para voltar a aparecer. Se se perder 3 vezes no mesmo traço, pausa e pede ajuda;
  7. no fim pede uma foto sem o robô, grava `log.csv` e chama a avaliação.

### calibrate.py (medir o robô verdadeiro)

- `record`: põe as rodas a uma velocidade fixa durante um tempo e anota a posição e o ângulo do marcador em cada foto.
- `fit_circle`: encontra o círculo que passa melhor por um monte de pontos.
- `wait_for_go`: espera pelo ESPAÇO com o robô à vista.
- `main`: o robô faz duas danças:
  1. anda em frente 3 s e volta. Daí sai a velocidade real (`MM_S_PER_UNIT`), se o marcador está torto (`HEADING_OFFSET_DEG`) e se as rodas são diferentes (o robô faz uma curvinha).
  2. roda no sítio mais de uma volta, para um lado e para o outro. O marcador faz um círculo à volta do ponto onde o robô roda, que é onde está a caneta. O centro do círculo dá o `PEN_OFFSET_MM`. A rapidez a rodar dá a `WHEEL_BASE_MM`.
  Os valores dependem uns dos outros, por isso as contas repetem-se 4 vezes até acertarem. Grava tudo no `calibration.json`.

### evaluate.py (correu bem?)

- `_seg_dist`: distância de um ponto a um bocadinho de linha reta.
- `dist_to_polyline`: distância de um ponto a um traço inteiro (o bocadinho mais perto).
- `nearest_on_polyline`: o ponto do traço mais perto.
- `constant_shift`: vê se o desenho todo ficou deslocado para o mesmo lado. Se ficou, a forma está certa, só está no sítio errado.
- `resample`: põe pontos de 1 em 1 mm ao longo de um traço.
- `path_metrics`: compara o caminho que a câmara viu com o plano: distância média, a pior, quanto do plano tem caminho a menos de 2 mm, e o erro no início de cada traço.
- `estimated_strokes`: tira do registo as posições da caneta enquanto estava a desenhar.
- `photo_metrics`: pega na foto final, endireita-a, encontra a tinta e compara a tinta com o plano. Mede o desenho **verdadeiro** no papel.
- `draw_comparison`: faz a imagem `plan_vs_drawn.png` (verde grosso = plano, azul = o que a câmara viu, cinzento = viagens sem caneta).
- `evaluate`: faz tudo e grava `metrics.json`.

### Programas de teste

- `list_cameras.py`: mostra todas as câmaras com número, nome e se dão imagem. `preview` mostra a imagem, `check` testa uma câmara, `main` testa todas.
- `thymio_test.py`: confirma que o computador fala com o Thymio: luz verde, roda para um lado, para o outro, e mostra os botões que carregas durante 5 s.
- `track_test.py`: testa a câmara sem o robô. Mexes o marcador à mão e vês a posição em mm, o ângulo, o tremer (jitter) e o rasto numa vista de cima com uma grelha de 5 em 5 cm.

## Perguntas que o professor pode fazer

### Como é que as curvas ficam tão perfeitas?

Não é uma coisa só, são várias juntas:

- **Uma curva é feita de muitos pauzinhos.** Tal como um círculo desenhado com muitos fósforos, cada curva é uma fila de linhas retas pequeninas, com pontos de 3 em 3 mm (`thin_points`). As letras são grandes (até 32 cm), por isso 3 mm é minúsculo ao pé da letra e o olho vê uma curva.
- **Nas curvas suaves o robô não para.** No `DRAW`, se o caminho vira menos de 22° num ponto, o robô acaba um pauzinho e passa logo para o seguinte, sem travar nem abrandar. Como as rodas não mudam de direção de repente, os cantinhos entre pauzinhos ficam arredondados. O resultado é uma curva lisa.
- **A câmara corrige o tempo todo.** Em cada foto vemos onde a caneta está **mesmo**. Se a caneta fugiu 5 mm para a esquerda da linha, o robô aponta um bocadinho para a direita até voltar (`theta_ref = direção da linha - atan(K_CROSS x distância)`). É como andar de bicicleta em cima de uma linha pintada: olhas e corriges.
- **Corrigimos o atraso da câmara.** A foto tem 0,32 s de atraso. Sem o `predict`, o robô corrigia tarde demais e fazia ziguezagues. Com ele, corrige onde o robô está agora.
- **Vai devagar.** 25 mm/s a desenhar. Devagar, cada correção é pequena e suave.
- **Os números são medidos, não adivinhados.** A calibração mede a velocidade real das rodas, a distância entre elas e onde está a caneta. Assim, quando pedimos uma curva, sai a curva que pedimos.
- **A linha de partida já é boa.** O M2 segue o **meio** do traço (esqueleto) e simplifica-o sem mudar a forma mais do que 1,5 píxeis (Douglas-Peucker).

### E os cantos bicudos (como no "v")?

Se o caminho vira mais de 22°, o robô abranda até ao canto, **para**, roda no sítio e continua. A caneta está no buraco do meio do Thymio, que é exatamente o ponto à volta do qual o robô roda. Por isso, rodar no sítio não risca nada (fica só um pontinho) e o canto fica afiado.

### Porque não usam odometria?

Odometria é contar as voltas das rodas para adivinhar onde se está. Os erros vão-se somando (uma roda escorrega um bocadinho e tudo fica torto para sempre). Com a câmara, cada foto diz a posição verdadeira, por isso o erro **não cresce**. A calibração mede quanto o robô se desvia sem câmara (as duas rodas nunca são exatamente iguais). Com a câmara, esse desvio é corrigido sozinho.

### Como sabem onde está a caneta, se o marcador está em cima do robô?

A caneta está sempre no mesmo sítio em relação ao marcador (está tudo preso ao robô). A calibração mediu esse sítio (`PEN_OFFSET_MM`). Depois é só pegar no centro do marcador e "andar" essa distância na direção para onde o marcador aponta (`robot_pose`).

### O que é a paralaxe e porque a corrigem?

O marcador do robô está 4 cm acima do papel. A câmara vê as coisas mais altas como se estivessem mais longe do centro da imagem (como um prédio alto numa foto de drone, que parece inclinado para fora). Sem correção, o desenho saía uns 3% mais pequeno. A correção puxa o marcador para o ponto debaixo da câmara, na proporção (1200 - 40) / 1200. O `_locate_camera` descobre onde é esse ponto, porque se a câmara estiver inclinada só 2°, ele já fica uns 4 cm ao lado do centro da imagem.

### Porque é que às vezes a palavra fica mais pequena?

Porque o robô tem de ficar sempre à vista da câmara. O `fits_view` verifica, para todos os pontos do desenho e para todas as direções do robô, que o marcador não sai da imagem nem tapa um marcador de canto. Se não der, o `make_plan` encolhe a palavra 5% de cada vez.

### Como é que chegam ao início de cada traço tão certinho?

Em duas fases. Primeiro o robô vai, sem caneta, até um ponto 15 mm **antes** do início, no prolongamento do traço. Depois entra a direito e devagar. Assim chega já virado para o lado certo, em vez de chegar de lado e ter de rodar em cima do ponto. Se falhar por mais de 4 mm, volta atrás e repete.

### O que acontece se a câmara perder o robô?

Depois de 5 fotos sem ver o marcador, o robô para. Durante meio segundo faz marcha atrás do último movimento (estava à vista um instante antes, por isso recuar costuma trazê-lo de volta). Se isto acontecer 3 vezes no mesmo traço, o programa pausa e pede para o pores de volta e carregares no `p`.

### Porque é que o robô não recebe uma ordem a cada foto?

O rádio do Thymio é lento. Se mandássemos ordens a toda a hora, elas ficavam numa fila e o robô fazia ordens com segundos de atraso. Por isso mandamos no máximo 10 por segundo e só quando a ordem muda mesmo. As ordens de parar passam sempre logo.

### Porque é que a homografia é medida no início e depois trancada?

A câmara está num tripé e não se mexe. Medindo no início (mediana de pelo menos 15 fotos), fica muito estável. E depois não importa se o robô tapa um canto enquanto desenha.

### Como sabem se o desenho ficou bom?

Duas maneiras (`evaluate.py`): (1) comparar o caminho que a câmara viu com o plano, e (2) tirar uma foto final sem o robô, endireitá-la, encontrar a tinta e compará-la com o plano. A segunda mede o desenho verdadeiro no papel.

### Porque é que o robô às vezes desenha um traço ao contrário?

De propósito. O `order_from` escolhe sempre o traço mais perto, por qualquer uma das pontas. Assim o robô anda menos sem caneta e há menos trocas de caneta.
