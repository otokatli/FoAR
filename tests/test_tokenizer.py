import unittest
import torch
import MinkowskiEngine as ME
import numpy as np
from tokenizer import Sparse3DEncoder, ForceEncoder


class TestTokenizer(unittest.TestCase):
    def setUp(self):
        # Determine device (MinkowskiEngine requires CPU or CUDA)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Running tests on: {self.device}")

        # Constants for testing
        self.batch_size = 4
        self.input_dim = 6
        self.output_dim = 128  # Smaller dim for faster testing
        self.max_num_token = 50
        self.max_pos = 800

    def create_dummy_sparse_tensor(self, batch_size, input_dim):
        """
        Helper to generate a valid ME.SparseTensor for testing.
        """
        coords = []
        feats = []

        # Create random clouds with varying numbers of points
        for i in range(batch_size):
            num_points = np.random.randint(10, 100)

            # Generate random unique coordinates within a small range
            # [N, 3] -> x, y, z
            c = torch.randint(0, 50, (num_points, 3), dtype=torch.int32)

            # Create unique coordinates to satisfy ME requirements
            c = torch.unique(c, dim=0)
            actual_points = c.shape[0]

            # Features: [N, C]
            f = torch.randn((actual_points, input_dim), dtype=torch.float32)

            coords.append(c)
            feats.append(f)

        # ME.utils.sparse_collate automatically handles batch indices in coords
        batch_coords, batch_feats = ME.utils.sparse_collate(coords, feats)

        return ME.SparseTensor(
            features=batch_feats.to(self.device),
            coordinates=batch_coords.to(self.device)
        )

    def test_sparse_3d_encoder_shapes(self):
        """
        Verifies that Sparse3DEncoder produces the correct output shapes.
        """
        print("\nTesting Sparse3DEncoder Shapes...")
        encoder = Sparse3DEncoder(
            input_dim=self.input_dim, 
            output_dim=self.output_dim
        ).to(self.device)

        # 1. Create Input
        sinput = self.create_dummy_sparse_tensor(self.batch_size, self.input_dim)

        # 2. Forward Pass
        tokens, pos_emb, mask = encoder(sinput, max_num_token=self.max_num_token)

        # 3. Assertions
        # Check Batch Size
        self.assertEqual(tokens.shape[0], self.batch_size, "Batch size mismatch")
        self.assertEqual(pos_emb.shape[0], self.batch_size, "PosEmb batch size mismatch")
        self.assertEqual(mask.shape[0], self.batch_size, "Mask batch size mismatch")

        # Check Token Count (Seq Length)
        self.assertEqual(tokens.shape[1], self.max_num_token, "Token count mismatch")
        self.assertEqual(mask.shape[1], self.max_num_token, "Mask seq length mismatch")

        # Check Feature Dimension
        self.assertEqual(tokens.shape[2], self.output_dim, "Output embedding dim mismatch")
        self.assertEqual(pos_emb.shape[2], self.output_dim, "Pos embedding dim mismatch")

        # Check Mask Type
        self.assertTrue(mask.dtype == torch.bool, "Mask should be boolean")

        print("✓ Sparse3DEncoder shapes passed.")

    def test_sparse_3d_encoder_padding(self):
        """
        Verifies that padding logic works when point cloud is smaller than max_tokens.
        """
        print("\nTesting Sparse3DEncoder Padding...")
        encoder = Sparse3DEncoder(self.input_dim, self.output_dim).to(self.device)

        # Create a tiny cloud (e.g., 5 points) but ask for 50 tokens
        coords = [torch.randint(0, 10, (5, 3), dtype=torch.int32)]
        feats = [torch.randn(5, self.input_dim)]
        b_coords, b_feats = ME.utils.sparse_collate(coords, feats)
        sinput = ME.SparseTensor(b_feats.to(self.device), b_coords.to(self.device))

        max_tokens = 50
        tokens, _, mask = encoder(sinput, max_num_token=max_tokens)

        # Check if padding was applied (mask should be True for indices >= 5 approx)
        # Note: Downsampling in ResNet might reduce 5 points to even fewer, e.g., 1 or 2.
        # We just verify that the end of the sequence is masked.
        self.assertTrue(mask[0, -1].item() is True, "Last token should be masked (padding)")

        # Verify padded values are zero (optional, dependent on implementation)
        # self.assertTrue(torch.all(tokens[0, -1] == 0), "Padded tokens should be zero")

        print("✓ Sparse3DEncoder padding passed.")

    def test_force_encoder(self):
        """
        Verifies ForceEncoder logic.
        """
        print("\nTesting ForceEncoder...")
        encoder = ForceEncoder(
            num_obs_force=100, 
            input_dim=6, 
            output_dim=self.output_dim
        ).to(self.device)

        # Input: [Batch, Seq_Len, Dim]
        force_seq_len = 30
        force_input = torch.randn(self.batch_size, force_seq_len, 6).to(self.device)

        feat, pos, mask = encoder(force_input, batch_size=self.batch_size)

        # Assertions
        self.assertEqual(feat.shape, (self.batch_size, force_seq_len, self.output_dim))
        self.assertEqual(pos.shape, (self.batch_size, force_seq_len, self.output_dim))

        # Mask should be all False (valid) because force input is dense/fixed
        self.assertFalse(torch.any(mask), "Force mask should be all False for dense input")

        print("✓ ForceEncoder passed.")

    def test_variable_batch_decomposition(self):
        """
        Ensures that if we feed clouds of very different sizes, the batch split is handled correctly.
        """
        print("\nTesting Variable Batch Sizes...")
        encoder = Sparse3DEncoder(self.input_dim, self.output_dim).to(self.device)

        # Cloud 1: 100 points, Cloud 2: 10 points
        coords = [
            torch.randint(0, 50, (100, 3), dtype=torch.int32),
            torch.randint(0, 50, (10, 3), dtype=torch.int32)
        ]
        feats = [
            torch.randn(100, self.input_dim),
            torch.randn(10, self.input_dim)
        ]

        # Ensure uniqueness for ME
        coords[0] = torch.unique(coords[0], dim=0)
        coords[1] = torch.unique(coords[1], dim=0)
        # Resize feats to match unique coords
        feats[0] = feats[0][:coords[0].shape[0]]
        feats[1] = feats[1][:coords[1].shape[0]]

        b_coords, b_feats = ME.utils.sparse_collate(coords, feats)
        sinput = ME.SparseTensor(b_feats.to(self.device), b_coords.to(self.device))

        tokens, _, mask = encoder(sinput, max_num_token=50)

        self.assertEqual(tokens.shape[0], 2)
        print("✓ Variable batch decomposition passed.")

if __name__ == '__main__':
    unittest.main()
