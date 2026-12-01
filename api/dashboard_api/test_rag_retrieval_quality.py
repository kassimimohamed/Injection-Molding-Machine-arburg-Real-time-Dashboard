"""Focused unit tests for RAG candidate detection and ranking."""

import unittest
from unittest.mock import patch

from dashboard_api.rag_service import (
    _candidate_score,
    _deduplicate_pages,
    _looks_like_contents_page,
    _identifier_position,
    _is_explicit_documentation_gap,
    _remove_unrequested_interpretation,
    _requests_engineering_interpretation,
    _technical_identifiers,
    _expand_retrieval_query,
    _expand_retrieval_intent,
    _fallback_answer_shape,
    _select_diverse_pages,
    _merge_planned_evidence,
    answer_general_machine_question,
)


class RetrievalQualityTests(unittest.TestCase):
    def test_answer_shape_generalizes_by_logical_scope(self) -> None:
        self.assertEqual(_fallback_answer_shape("What is f3113?"), "bounded")
        for question in (
            "List the points for a broad electrical inspection",
            "Give a complete maintenance overview",
        ):
            with self.subTest(question=question):
                self.assertEqual(_fallback_answer_shape(question), "open_scope")

    @patch.dict("os.environ", {"GROQ_API_KEY": "test"})
    @patch(
        "dashboard_api.rag_service.groq_generate",
        return_value='{"standalone_intent":"Plan maintenance from 5000 machine operating hours","resolved_user_intent":"Determine applicable maintenance at the supplied operating time","reasoning_goal":"Compare the supplied counter with documented intervals","known_facts":["machine counter is about 5000 hours"],"unknown_facts":["maintenance history","pump operating hours"],"required_relationships":["counter basis to maintenance interval"],"comparison_variables":["machine hours","pump hours","calendar time"],"response_language":"English","user_intent":"maintenance","subsystem":["machine"],"process":[],"symptom":[],"manual_terms_de":["Wartungsplan"],"manual_terms_en":["maintenance schedule"],"measurement_terms":["operating hours"],"inspection_terms":["inspection"],"requested_answer_type":"maintenance plan","required_evidence_categories":["operating-hour tasks","pump-hour tasks","calendar tasks"],"complexity":"multi_evidence","retrieval_queries":["maintenance schedule operating hours","pump hours hydraulic maintenance","calendar periodic inspection"],"exact_identifiers":[],"semantic_query":"maintenance planning by operating time"}',
    )
    def test_planner_returns_multi_query_evidence_plan(self, _generate) -> None:
        intent = _expand_retrieval_intent(
            "Machine has around 5000 operating hours, what should we inspect now?",
            plan_retrieval=True,
        )
        self.assertEqual(intent["complexity"], "multi_evidence")
        self.assertEqual(len(intent["retrieval_queries"]), 3)
        self.assertIn("pump-hour tasks", intent["required_evidence_categories"])
        self.assertEqual(intent["reasoning_goal"], "Compare the supplied counter with documented intervals")
        self.assertIn("maintenance history", intent["unknown_facts"])
        self.assertEqual(intent["response_language"], "English")

    def test_planned_evidence_is_page_deduplicated(self) -> None:
        item = {
            "citation_id": "S1", "chunk_id": "a", "document": "manual.pdf",
            "page": 10, "text": "maintenance hydraulic filter inspection",
            "retrieval_score": 1.0, "similarity": 0.7,
        }
        duplicate_page = {**item, "chunk_id": "b", "retrieval_score": 0.8}
        merged = _merge_planned_evidence(
            [{"evidence": [item]}, {"evidence": [duplicate_page]}], 5
        )
        self.assertEqual(len(merged), 1)

    @patch("dashboard_api.rag_service.answer_manual_question")
    @patch("dashboard_api.rag_service._build_hybrid_context")
    def test_numeric_maintenance_request_forces_multi_evidence_plan(
        self, retrieve, answer
    ) -> None:
        retrieve.return_value = {"evidence": []}
        answer.return_value = {"status": "insufficient_evidence"}
        intent = {
            "standalone_intent": "Maintenance after 5000 operating hours",
            "user_intent": "maintenance",
            "complexity": "direct_procedure",
            "semantic_query": "maintenance after operating hours",
            "retrieval_queries": ["maintenance schedule operating hours"],
            "required_evidence_categories": ["pump-hour tasks", "calendar tasks"],
            "lexical_concepts": [],
            "identifiers": [],
        }
        answer_general_machine_question("question", "question", intent)
        self.assertEqual(retrieve.call_count, 3)
        package = answer.call_args.kwargs["retrieval_package"]
        self.assertEqual(package["retrieval_diagnostics"]["complexity"], "multi_evidence")
        self.assertTrue(answer.call_args.kwargs["general_assistant"])

    @patch("dashboard_api.rag_service.answer_manual_question")
    @patch("dashboard_api.rag_service._build_hybrid_context")
    def test_identifier_definition_stays_on_single_query_path(self, retrieve, answer) -> None:
        retrieve.return_value = {"evidence": []}
        answer.return_value = {"status": "insufficient_evidence"}
        intent = {
            "standalone_intent": "Define f3113",
            "user_intent": "definition",
            "complexity": "troubleshooting",
            "semantic_query": "f3113",
            "retrieval_queries": ["f3113", "measurement chart", "alarm f3113"],
            "required_evidence_categories": [],
            "lexical_concepts": [],
            "identifiers": ["f3113"],
        }
        answer_general_machine_question("f3113", "f3113", intent)
        self.assertEqual(retrieve.call_count, 1)

    def test_exact_f_code_lookup(self) -> None:
        self.assertEqual(_technical_identifiers("What is f3113?"), ["f3113"])

    def test_exact_node_id_lookup(self) -> None:
        self.assertEqual(
            _technical_identifiers("Read ns=2;i=201722 please"),
            ["ns=2;i=201722"],
        )

    def test_natural_language_semantic_question(self) -> None:
        self.assertEqual(_technical_identifiers("What is the function of the injection unit?"), [])

    def test_lexical_maintenance_question(self) -> None:
        self.assertEqual(
            _technical_identifiers("What maintenance is required for the clamping unit?"),
            [],
        )

    def test_identifier_case_order_and_duplicate_removal(self) -> None:
        self.assertEqual(
            _technical_identifiers("X701 then f99172 and X701"),
            ["X701", "f99172"],
        )

    @staticmethod
    def _planned_item(chunk_id: str, document: str, page: int, text: str) -> dict:
        return {
            "citation_id": "S1",
            "chunk_id": chunk_id,
            "document": document,
            "page": page,
            "page_chunk_index": 0,
            "text": text,
            "retrieval_score": 1.0,
            "similarity": 0.8,
        }

    @patch("dashboard_api.rag_service.answer_manual_question")
    @patch("dashboard_api.rag_service._audit_evidence")
    @patch("dashboard_api.rag_service._build_hybrid_context")
    def test_bounded_question_uses_one_round(self, retrieve, audit, answer) -> None:
        item = self._planned_item("id", "manual.pdf", 10, "Definition of f3113")
        retrieve.return_value = {"evidence": [item]}
        audit.return_value = {
            "evidence_sufficient": True, "approved_chunk_ids": ["id"],
            "rejected_chunk_ids": [], "missing_evidence": [], "followup_queries": [],
            "coverage_map": [], "fallback_used": False, "audit_seconds": 0.01,
        }
        answer.return_value = {"status": "answered"}
        intent = {
            "answer_shape": "bounded", "complexity": "simple",
            "standalone_intent": "Define f3113", "semantic_query": "f3113",
            "retrieval_queries": ["f3113"], "identifiers": ["f3113"],
            "user_intent": "definition", "required_evidence_categories": [],
        }
        answer_general_machine_question("What is f3113?", "f3113", intent)
        package = answer.call_args.kwargs["retrieval_package"]
        self.assertEqual(package["retrieval_diagnostics"]["answer_shape"], "bounded")
        self.assertEqual(package["retrieval_diagnostics"]["retrieval_round_count"], 1)
        self.assertEqual(retrieve.call_count, 1)
        self.assertFalse(retrieve.call_args.kwargs["discovery_mode"])

    @patch("dashboard_api.rag_service.answer_manual_question")
    @patch("dashboard_api.rag_service._audit_evidence")
    @patch("dashboard_api.rag_service._build_hybrid_context")
    def test_open_scope_uses_one_coverage_driven_second_round(self, retrieve, audit, answer) -> None:
        first = self._planned_item("a", "manual-a.pdf", 10, "Guard inspection and emergency stop verification")
        second = self._planned_item("b", "manual-b.pdf", 40, "Temperature controller calibration procedure")
        retrieve.side_effect = [{"evidence": [first]}, {"evidence": [second]}]
        audit.side_effect = [
            {
                "evidence_sufficient": False, "approved_chunk_ids": ["a"],
                "rejected_chunk_ids": [], "missing_evidence": ["area revealed on page 10"],
                "followup_queries": ["documented area B inspection"],
                "coverage_map": [{"scope_item": "area B", "has_sufficient_evidence": False}],
                "fallback_used": False, "audit_seconds": 0.01,
            },
            {
                "evidence_sufficient": True, "approved_chunk_ids": ["a", "b"],
                "rejected_chunk_ids": [], "missing_evidence": [], "followup_queries": [],
                "coverage_map": [
                    {"scope_item": "area A", "has_sufficient_evidence": True},
                    {"scope_item": "area B", "has_sufficient_evidence": True},
                ],
                "fallback_used": False, "audit_seconds": 0.01,
            },
        ]
        answer.return_value = {"status": "answered"}
        intent = {
            "answer_shape": "open_scope", "complexity": "multi_evidence",
            "standalone_intent": "global machine inspection", "semantic_query": "machine inspection",
            "retrieval_queries": ["global machine inspection"], "identifiers": [],
            "user_intent": "inspection", "required_evidence_categories": [],
        }
        answer_general_machine_question(
            "steps to follow for a global machine inspection, list points, with a short description of task",
            "global machine inspection", intent,
        )
        package = answer.call_args.kwargs["retrieval_package"]
        diagnostics = package["retrieval_diagnostics"]
        self.assertTrue(diagnostics["discovery_mode"])
        self.assertEqual(diagnostics["retrieval_round_count"], 2)
        self.assertEqual(diagnostics["second_round_queries"], ["documented area B inspection"])
        self.assertEqual({item["document"] for item in package["evidence"]}, {"manual-a.pdf", "manual-b.pdf"})
        self.assertEqual(retrieve.call_count, 2)

    @patch("dashboard_api.rag_service.answer_manual_question")
    @patch("dashboard_api.rag_service._audit_evidence")
    @patch("dashboard_api.rag_service._build_hybrid_context")
    def test_open_scope_has_hard_two_round_cap_and_keeps_documented_portion(
        self, retrieve, audit, answer
    ) -> None:
        first = self._planned_item("a", "manual-a.pdf", 10, "Guard inspection procedure")
        second = self._planned_item("b", "manual-b.pdf", 20, "Temperature calibration requirement")
        retrieve.side_effect = [{"evidence": [first]}, {"evidence": [second]}]
        incomplete = lambda ids: {
            "evidence_sufficient": False, "approved_chunk_ids": ids,
            "rejected_chunk_ids": [], "missing_evidence": ["specific remaining gap"],
            "followup_queries": ["specific gap query"],
            "coverage_map": [{"scope_item": "remaining scope", "has_sufficient_evidence": False}],
            "fallback_used": False, "audit_seconds": 0.01,
        }
        audit.side_effect = [incomplete(["a"]), incomplete(["a", "b"])]
        answer.return_value = {"status": "answered"}
        intent = {
            "answer_shape": "open_scope", "complexity": "multi_evidence",
            "standalone_intent": "overview", "semantic_query": "overview",
            "retrieval_queries": ["overview"], "identifiers": [],
            "user_intent": "inspection", "required_evidence_categories": [],
        }
        answer_general_machine_question("Give a complete inspection overview", "overview", intent)
        package = answer.call_args.kwargs["retrieval_package"]
        self.assertEqual(retrieve.call_count, 2)
        self.assertEqual(audit.call_count, 2)
        self.assertEqual(package["retrieval_diagnostics"]["retrieval_round_count"], 2)
        self.assertTrue(package["retrieval_sufficient"])
        self.assertEqual(len(package["evidence"]), 2)

    @patch("dashboard_api.rag_service.answer_manual_question")
    @patch("dashboard_api.rag_service._audit_evidence")
    @patch("dashboard_api.rag_service._build_hybrid_context")
    def test_irrelevant_evidence_is_not_sent_to_answer_model(self, retrieve, audit, answer) -> None:
        electrical = self._planned_item("electrical", "manual.pdf", 5, "Electrical inspection")
        lubrication = self._planned_item("lubrication", "manual.pdf", 50, "Central lubrication")
        retrieve.return_value = {"evidence": [electrical, lubrication]}
        audit.return_value = {
            "evidence_sufficient": True, "approved_chunk_ids": ["electrical"],
            "rejected_chunk_ids": ["lubrication"], "missing_evidence": [],
            "followup_queries": [], "coverage_map": [], "fallback_used": False,
            "audit_seconds": 0.01,
        }
        answer.return_value = {"status": "answered"}
        intent = {
            "answer_shape": "bounded", "complexity": "direct_procedure",
            "standalone_intent": "electrical inspection", "semantic_query": "electrical inspection",
            "retrieval_queries": ["electrical inspection"], "identifiers": [],
            "user_intent": "inspection", "required_evidence_categories": [],
        }
        answer_general_machine_question("Where should electrical inspection start?", "electrical", intent)
        evidence = answer.call_args.kwargs["retrieval_package"]["evidence"]
        self.assertEqual([item["chunk_id"] for item in evidence], ["electrical"])

    def test_f_code_does_not_match_longer_numeric_code(self) -> None:
        self.assertEqual(_identifier_position("Display f31130 reference", "f3113"), -1)
        self.assertGreaterEqual(_identifier_position("Parameter f3113I NodeId", "f3113"), 0)

    @patch.dict("os.environ", {"GROQ_API_KEY": "test"})
    @patch(
        "dashboard_api.rag_service.groq_generate",
        return_value='{"standalone_intent":"Define f3113","user_intent":"definition","subsystem":[],"process":[],"symptom":[],"manual_terms_de":["Messgrafik"],"manual_terms_en":["measurement chart"],"measurement_terms":[],"inspection_terms":[],"exact_identifiers":["f3113"],"semantic_query":"ARBURG measurement chart parameter f3113"}',
    )
    def test_original_query_and_identifier_preserved_during_expansion(self, _generate) -> None:
        expanded = _expand_retrieval_query("What is f3113?")
        self.assertTrue(expanded.startswith("What is f3113?\n"))
        self.assertIn("f3113", expanded)

    @patch.dict("os.environ", {"GROQ_API_KEY": "test"})
    @patch(
        "dashboard_api.rag_service.groq_generate",
        return_value='{"standalone_intent":"Explain prolonged dosing and plasticizing","user_intent":"diagnosis","subsystem":["Plastifiziereinheit","plasticizing unit"],"process":["Dosieren","dosing","Plastifizieren","plasticizing"],"symptom":["long dosing time"],"manual_terms_de":["Dosierzeit","Schneckendrehzahl","Staudruck"],"manual_terms_en":["dosing time","screw speed","back pressure"],"measurement_terms":["Dosierzeit"],"inspection_terms":[],"exact_identifiers":[],"semantic_query":"Injection moulding dosing and plasticizing process; prolonged dosing time, screw speed and back pressure"}',
    )
    def test_structured_intent_drives_compact_semantic_query(self, _generate) -> None:
        intent = _expand_retrieval_intent(
            "Why could the screw take longer than usual to prepare the material?"
        )
        self.assertEqual(intent["user_intent"], "diagnosis")
        self.assertIn("Dosierzeit", intent["lexical_concepts"])
        self.assertIn("back pressure", intent["semantic_query"])

    @patch.dict("os.environ", {"GROQ_API_KEY": "test"})
    @patch(
        "dashboard_api.rag_service.groq_generate",
        return_value='{"standalone_intent":"Screw diagnosis","user_intent":"diagnosis","subsystem":["screw"],"process":[],"symptom":[],"manual_terms_de":[],"manual_terms_en":[],"measurement_terms":[],"inspection_terms":[],"exact_identifiers":["Screw"],"semantic_query":"screw diagnosis"}',
    )
    def test_expansion_cannot_invent_exact_identifier(self, _generate) -> None:
        intent = _expand_retrieval_intent("Why is the screw slow?")
        self.assertEqual(intent["identifiers"], [])

    def test_diversity_avoids_near_duplicate_second_page(self) -> None:
        common = {"exact_identifiers": []}
        ranked = [
            dict(common, document="m.pdf", page=1, retrieval_score=1.0, text="dosing screw speed back pressure material process"),
            dict(common, document="m.pdf", page=2, retrieval_score=0.99, text="dosing screw speed back pressure material process details"),
            dict(common, document="m.pdf", page=3, retrieval_score=0.95, text="inspection drive temperature heater control"),
        ]
        selected = _select_diverse_pages(ranked, 2, True)
        self.assertEqual([item["page"] for item in selected], [1, 3])

    def test_contents_page_detected(self) -> None:
        toc = "Table of contents 9.1 Cleaning 643 9.2 Screw tips 661 9.3 Oil 680 9.4 Filter 690 9.5 Lubrication 701"
        self.assertTrue(_looks_like_contents_page(toc))

    def test_substantive_match_not_classified_as_contents(self) -> None:
        substantive = "The central lubrication pump supplies lubricant to the connected metering units."
        self.assertFalse(_looks_like_contents_page(substantive))

    def test_duplicate_pages_are_removed(self) -> None:
        items = [
            {"document": "manual.pdf", "page": 4, "chunk_id": "best"},
            {"document": "manual.pdf", "page": 4, "chunk_id": "duplicate"},
            {"document": "manual.pdf", "page": 5, "chunk_id": "next"},
        ]
        retained = _deduplicate_pages(items, 5)
        self.assertEqual([item["chunk_id"] for item in retained], ["best", "next"])

    def test_contents_page_does_not_outrank_direct_substantive_match(self) -> None:
        common = {
            "exact_identifiers": [],
            "lexical_score": 1.0,
            "semantic_similarity": 0.7,
            "ranks": {"lexical": 1, "semantic": 1},
        }
        toc = dict(common, text="Table of contents 1.1 Injection 10 1.2 Unit 11 1.3 Function 12 1.4 Maintenance 13 1.5 Safety 14")
        direct = dict(common, text="The injection unit melts the moulding compound and injects it into the mould.")
        self.assertGreater(
            _candidate_score(direct, ["injection", "unit", "function"], True),
            _candidate_score(toc, ["injection", "unit", "function"], True),
        )

    def test_explicit_documentation_gap_is_preserved(self) -> None:
        self.assertTrue(
            _is_explicit_documentation_gap(
                "Diese Angabe ist in der verfügbaren ARBURG-Dokumentation nicht dokumentiert."
            )
        )

    def test_general_uncited_claim_is_not_a_documentation_gap(self) -> None:
        self.assertFalse(
            _is_explicit_documentation_gap("The pressure is probably 500 bar.")
        )

    def test_interpretation_is_only_enabled_for_diagnostic_questions(self) -> None:
        self.assertFalse(_requests_engineering_interpretation("What is f3113?"))
        self.assertFalse(_requests_engineering_interpretation("What is the maximum pressure?"))
        self.assertTrue(_requests_engineering_interpretation("What could cause pressure to fluctuate?"))
        self.assertTrue(_requests_engineering_interpretation("What should I check first?"))

    def test_unrequested_interpretation_is_removed(self) -> None:
        answer = "Laut Dokumentation ist f3113 Messgrafik 1 [S1].\n\n**2. Engineering interpretation:**\nMaybe pressure."
        self.assertEqual(
            _remove_unrequested_interpretation(answer),
            "Laut Dokumentation ist f3113 Messgrafik 1 [S1].",
        )


if __name__ == "__main__":
    unittest.main()
