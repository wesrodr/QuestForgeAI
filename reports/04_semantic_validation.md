# Auditoria adicional de ader?ncia ao plano

Contagem lexical conservadora dos campos CONTEXTO, OBJETIVO e OBSTACULO contra ?ncoras do plano; ? apenas uma heur?stica e n?o foi tratada como avalia??o humana. O v?nculo lexical da recompensa ? diagn?stico, pois recompensas v?lidas podem ser causais sem repetir palavras do objetivo.

```json
[
  {
    "source_file": "04_evaluation.json",
    "n": 32,
    "anchor_audit": {
      "integral": {
        "context_anchor": 1,
        "objective_anchor": 4,
        "obstacle_goal_link": 21,
        "reward_goal_lexical_link": 10,
        "strict_all_three": 0,
        "n": 32
      },
      "fieldwise": {
        "context_anchor": 11,
        "objective_anchor": 12,
        "obstacle_goal_link": 15,
        "reward_goal_lexical_link": 9,
        "strict_all_three": 6,
        "n": 32
      }
    }
  },
  {
    "source_file": "04_evaluation_polished.json",
    "n": 45,
    "anchor_audit": {
      "integral": {
        "context_anchor": 3,
        "objective_anchor": 0,
        "obstacle_goal_link": 12,
        "reward_goal_lexical_link": 3,
        "strict_all_three": 0,
        "n": 45
      },
      "fieldwise": {
        "context_anchor": 21,
        "objective_anchor": 19,
        "obstacle_goal_link": 17,
        "reward_goal_lexical_link": 12,
        "strict_all_three": 5,
        "n": 45
      }
    }
  },
  {
    "source_file": "04_authored_validation.json",
    "n": 20,
    "anchor_audit": {
      "integral": {
        "context_anchor": 3,
        "objective_anchor": 2,
        "obstacle_goal_link": 10,
        "reward_goal_lexical_link": 7,
        "strict_all_three": 0,
        "n": 20
      },
      "fieldwise": {
        "context_anchor": 0,
        "objective_anchor": 0,
        "obstacle_goal_link": 6,
        "reward_goal_lexical_link": 2,
        "strict_all_three": 0,
        "n": 20
      }
    }
  },
  {
    "source_file": "04_authored_polish.json",
    "n": 20,
    "anchor_audit": {
      "integral": {
        "context_anchor": 1,
        "objective_anchor": 3,
        "obstacle_goal_link": 5,
        "reward_goal_lexical_link": 3,
        "strict_all_three": 0,
        "n": 20
      },
      "fieldwise": {
        "context_anchor": 0,
        "objective_anchor": 0,
        "obstacle_goal_link": 11,
        "reward_goal_lexical_link": 10,
        "strict_all_three": 0,
        "n": 20
      }
    }
  }
]
```
