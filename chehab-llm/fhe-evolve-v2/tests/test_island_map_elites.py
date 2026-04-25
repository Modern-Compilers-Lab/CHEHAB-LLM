"""
Tests for per-island MAP-Elites functionality in fhe_evolve.database

This test suite ensures that the per-island MAP-Elites implementation
works correctly and prevents regression to the old global feature map
that caused duplicate program chains.
"""

import unittest
import uuid
from fhe_evolve.config import Config
from fhe_evolve.database import Program, ProgramDatabase


class TestIslandMapElites(unittest.TestCase):
    """Tests for per-island MAP-Elites implementation"""

    def setUp(self):
        """Set up test database with multiple islands"""
        config = Config()
        config.database.in_memory = True
        config.database.num_islands = 3
        config.database.feature_bins = 5  # 5x5 grid
        self.db = ProgramDatabase(config.database)

    def _create_test_program(self, program_id: str, score: float, features: list, island: int = 0) -> Program:
        """Helper to create a test program with specific features.

        Maps the synthetic ``score`` arg to objective metrics so that higher
        ``score`` Pareto-dominates lower ``score`` (objectives are minimised).
        ``features`` is bound to the MAP-Elites feature dimensions
        ``vectorization_ratio`` and ``rotation_share``.
        """
        vec_ratio = features[0] if len(features) > 0 else 0.0
        rot_share = features[1] if len(features) > 1 else 0.0
        program = Program(
            id=program_id,
            code=f"def func_{program_id}(): return {score}",
            language="python",
            metrics={
                "correctness": 1.0,
                "raw_mul_depth": 1.0 - score,
                "raw_weighted_cost": 1.0 - score,
                "vectorization_ratio": vec_ratio,
                "rotation_share": rot_share,
            },
            metadata={"island": island},
        )
        return program

    def test_island_feature_maps_initialization(self):
        """Test that each island gets its own feature map"""
        # Verify we have the correct number of island feature maps
        self.assertEqual(len(self.db.island_feature_maps), 3)
        
        # Each island feature map should be empty initially
        for i, feature_map in enumerate(self.db.island_feature_maps):
            self.assertEqual(len(feature_map), 0, f"Island {i} feature map should be empty initially")
            self.assertIsInstance(feature_map, dict, f"Island {i} feature map should be a dictionary")

    def test_program_added_to_correct_island_feature_map(self):
        """Test that programs are added to their island's specific feature map"""
        # Create programs for different islands
        prog1 = self._create_test_program("prog1", 0.8, [0.1, 0.2], island=0)
        prog2 = self._create_test_program("prog2", 0.7, [0.3, 0.4], island=1)
        prog3 = self._create_test_program("prog3", 0.9, [0.5, 0.6], island=2)

        # Add programs to database with explicit target islands
        self.db.add(prog1, target_island=0)
        self.db.add(prog2, target_island=1)
        self.db.add(prog3, target_island=2)

        # Verify each program appears only in its island's feature map
        self.assertEqual(len(self.db.island_feature_maps[0]), 1)
        self.assertEqual(len(self.db.island_feature_maps[1]), 1)
        self.assertEqual(len(self.db.island_feature_maps[2]), 1)

        # Verify the correct programs are in each island's map (values are now lists)
        def _all_ids(island_map):
            """Flatten Pareto-front lists into a single set of program IDs."""
            return {pid for front in island_map.values() for pid in front}

        self.assertIn("prog1", _all_ids(self.db.island_feature_maps[0]))
        self.assertIn("prog2", _all_ids(self.db.island_feature_maps[1]))
        self.assertIn("prog3", _all_ids(self.db.island_feature_maps[2]))

        # Verify programs don't appear in other islands' feature maps
        self.assertNotIn("prog1", _all_ids(self.db.island_feature_maps[1]))
        self.assertNotIn("prog1", _all_ids(self.db.island_feature_maps[2]))
        self.assertNotIn("prog2", _all_ids(self.db.island_feature_maps[0]))
        self.assertNotIn("prog2", _all_ids(self.db.island_feature_maps[2]))

    def test_feature_coordinate_isolation(self):
        """Test that same feature coordinates in different islands don't conflict"""
        # Create programs with identical features but on different islands
        prog1 = self._create_test_program("prog1", 0.8, [0.1, 0.2], island=0)
        prog2 = self._create_test_program("prog2", 0.9, [0.1, 0.2], island=1)  # Same features, different island

        self.db.add(prog1, target_island=0)
        self.db.add(prog2, target_island=1)

        # Both programs should be added successfully (no conflict)
        self.assertIsNotNone(self.db.get("prog1"))
        self.assertIsNotNone(self.db.get("prog2"))

        # Each should be in their respective island's feature map (values are lists)
        all_ids_0 = {pid for front in self.db.island_feature_maps[0].values() for pid in front}
        all_ids_1 = {pid for front in self.db.island_feature_maps[1].values() for pid in front}
        self.assertIn("prog1", all_ids_0)
        self.assertIn("prog2", all_ids_1)

    def test_better_program_replaces_in_island_feature_map(self):
        """Test that a better program replaces existing program in same island's cell"""
        # Create two programs with different code but same feature coords (both
        # lack vectorization_ratio/rotation_share, so both land in cell (0,0)).
        prog1 = Program(
            id="prog1",
            code="def test_function_a(): return 42",
            language="python",
            metrics={
                "correctness": 1.0,
                "raw_mul_depth": 0.5, "raw_weighted_cost": 0.5,
                "vectorization_ratio": 0.0, "rotation_share": 0.0,
            },
            metadata={"island": 0},
        )

        prog2 = Program(
            id="prog2",
            code="def test_function_b(): return 99",  # Different code to pass hash check
            language="python",
            metrics={  # Pareto-dominates prog1: lower on both objectives.
                "correctness": 1.0,
                "raw_mul_depth": 0.2, "raw_weighted_cost": 0.2,
                "vectorization_ratio": 0.0, "rotation_share": 0.0,
            },
            metadata={"island": 0},
        )

        # Add first program
        self.db.add(prog1, target_island=0)

        # Should be in the feature map (values are now lists of IDs)
        all_ids_before = {pid for front in self.db.island_feature_maps[0].values() for pid in front}
        self.assertIn("prog1", all_ids_before)

        # Add better program with same feature coordinates
        self.db.add(prog2, target_island=0)

        # The better program should be in the Pareto front for that cell
        all_ids_after = {pid for front in self.db.island_feature_maps[0].values() for pid in front}
        self.assertIn("prog2", all_ids_after)

        # The better program should always be in the database
        self.assertIsNotNone(self.db.get("prog2"))

    def test_global_best_program_tracks_across_islands(self):
        """Test that global best program is tracked correctly across all islands"""
        # Create programs with different scores on different islands
        prog1 = self._create_test_program("prog1", 0.5, [0.1, 0.1], island=0)
        prog2 = self._create_test_program("prog2", 0.9, [0.2, 0.2], island=1)  # Best
        prog3 = self._create_test_program("prog3", 0.7, [0.3, 0.3], island=2)

        self.db.add(prog1, target_island=0)
        self.db.add(prog2, target_island=1)
        self.db.add(prog3, target_island=2)

        # Global best should be prog2
        best = self.db.get_best_program()
        self.assertIsNotNone(best)
        self.assertEqual(best.id, "prog2")

    def test_no_migrant_suffix_generation(self):
        """Test that no programs with _migrant suffixes are created"""
        # Add several programs
        for i in range(10):
            prog = self._create_test_program(f"prog{i}", 0.5 + i*0.1, [0.1 + i*0.1, 0.2], island=i % 3)
            self.db.add(prog)

        # Get all program IDs from all islands (values are now lists)
        all_program_ids = set()
        for island_map in self.db.island_feature_maps:
            for front in island_map.values():
                all_program_ids.update(front)

        # Verify no program ID contains '_migrant'
        migrant_programs = [pid for pid in all_program_ids if '_migrant' in pid]
        self.assertEqual(len(migrant_programs), 0, 
                        f"Found programs with _migrant suffix: {migrant_programs}")

    def test_checkpoint_serialization_preserves_island_maps(self):
        """Test that saving/loading preserves island feature maps correctly"""
        import tempfile
        import shutil
        
        # Add programs to different islands
        prog1 = self._create_test_program("prog1", 0.8, [0.1, 0.2], island=0)
        prog2 = self._create_test_program("prog2", 0.7, [0.3, 0.4], island=1)
        
        self.db.add(prog1, target_island=0)
        self.db.add(prog2, target_island=1)

        # Get the current state
        original_maps = [dict(island_map) for island_map in self.db.island_feature_maps]

        # Save to temporary directory
        temp_dir = tempfile.mkdtemp()
        try:
            self.db.save(temp_dir)

            # Create new database and load from checkpoint
            config = Config()
            config.database.in_memory = True
            config.database.num_islands = 3
            new_db = ProgramDatabase(config.database)
            new_db.load(temp_dir)

            # Verify island feature maps are preserved
            self.assertEqual(len(new_db.island_feature_maps), 3)
            for i, (original_map, loaded_map) in enumerate(zip(original_maps, new_db.island_feature_maps)):
                self.assertEqual(original_map, loaded_map, 
                               f"Island {i} feature map not preserved correctly")
                               
        finally:
            shutil.rmtree(temp_dir)


if __name__ == '__main__':
    unittest.main()