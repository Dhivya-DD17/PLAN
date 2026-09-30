import torch.nn as nn
import torch.nn.functional as F
from env.base_class import State, Action
import torch
from torch.distributions import Categorical
import math

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-8):
        super(RMSNorm, self).__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        norm = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)
        return self.scale * x / norm

class LearnedParallelLiquidNN(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_heads=4):
        super().__init__()
        self.hidden_dim = hidden_dim
        
        # Liquid components
        self.U = nn.Linear(input_dim, hidden_dim)
        self.W = nn.Linear(hidden_dim, hidden_dim)
        self.tau = nn.Parameter(torch.ones(hidden_dim))
        self.dt = 1.0      
        
        # Attention for parallel processing
        self.attention = nn.MultiheadAttention(
            hidden_dim, num_heads, batch_first=True, dropout=0.1
        )
        
        # State update network
        self.state_net = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
    def forward(self, x):
        """
        Input → Encode → Look across time → Combine → Refine
        x: [B, T, D] #Batch size, timesteps, input dimension
        Returns: [B, T, H]
        """
        B, T, _ = x.shape
        
        # Compute input contributions in parallel
        Ux = self.U(x)  # [B, T, D] -> [B, T, H]
        
        # attention to capture temporal dependencies
        attn_out, _ = self.attention(Ux, Ux, Ux)  # [B, T, H]

        # Combine current input with attention context
        combined = torch.cat([Ux, attn_out], dim=-1)  # [B, T, 2H]
        estimated_h = self.state_net(combined)  # [B, T, H]
        
        # Apply liquid dynamics in parallel
        # LNN approximation part
        Wh = self.W(estimated_h)  # [B, T, H]
        dhdt = torch.tanh(Wh + Ux)
        h = estimated_h + self.dt * (dhdt - estimated_h) / (self.tau.view(1, 1, -1) + 1e-6)

        return h


class PLANEncoder(nn.Module):
    """
    PLAN Encoder: Replaces HGTMachineEncoderLayer + HGTOperationEncoderLayer
    """
    def __init__(self, d_model, d_hidden, num_layers=4, num_heads=8, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.num_layers = num_layers
        
        # Liquid networks for operations and machines
        self.op_liquid = LearnedParallelLiquidNN(d_model, d_model, num_heads)
        self.mch_liquid = LearnedParallelLiquidNN(d_model, d_model, num_heads)
        
        # Fusion layers
        self.operation_fusion = nn.Linear(d_model * 2, d_model)
        self.machine_fusion = nn.Linear(d_model * 2, d_model)
        nn.init.xavier_uniform_(self.operation_fusion.weight)
        nn.init.xavier_uniform_(self.machine_fusion.weight)
        nn.init.constant_(self.operation_fusion.bias, 0)
        nn.init.constant_(self.machine_fusion.bias, 0)
        
        # Normalization layers
        self.norm_op = RMSNorm(d_model)
        self.norm_mch = RMSNorm(d_model)
        
        # Projection layers
        self.op_proj = nn.Linear(d_model, d_model)
        self.mch_proj = nn.Linear(d_model, d_model)
        nn.init.xavier_uniform_(self.op_proj.weight)
        nn.init.xavier_uniform_(self.mch_proj.weight)
        nn.init.constant_(self.op_proj.bias, 0)
        nn.init.constant_(self.mch_proj.bias, 0)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, h_o, h_m, h_arc, state):
        """
        PLAN Encoder
        
        Args:
            h_o: size = [batch, num_ops, d_model]
            h_m: size = [batch, num_machines, d_model]
            h_arc: size = [batch, num_machines, num_ops, d_model]  # Note: machines first!
            state: State object
        """
        # Get shapes
        batch_size = h_o.size(0)
        num_ops = h_o.size(1)
        num_machines = h_m.size(1)
    
        # Process through liquid layers
        for i in range(self.num_layers):
            # 1. Process through liquid networks
            h_o_new = self.op_liquid(h_o)
            h_m_new = self.mch_liquid(h_m)
            
            # 2. Cross-attention using arc features
            # h_arc is [B, M, O, D]  transpose to [B, O, M, D]
            h_arc_transposed = h_arc.transpose(1, 2) 
            
            # Create attention weights from arc features
            attn_weights = h_arc_transposed.mean(dim=-1)  # [B, O, M]
            
            # Apply softmax along machine dimension (dim=-1)
            attn_weights = F.softmax(attn_weights, dim=-1)
            
            # mch_aggregated: [B, O, M] @ [B, M, D] = [B, O, D]
            mch_aggregated = torch.bmm(attn_weights, h_m)
           
            # op_aggregated: [B, M, O] @ [B, O, D] = [B, M, D]
            attn_weights_t = attn_weights.transpose(-1, -2)  # [B, M, O]
            op_aggregated = torch.bmm(attn_weights_t, h_o)
            
            # 3. Fusion: combine liquid output with cross-attended features
            h_o_fused = self.operation_fusion(torch.cat([h_o_new, mch_aggregated], dim=-1))
            h_m_fused = self.machine_fusion(torch.cat([h_m_new, op_aggregated], dim=-1))
            
            # 4. Residual connection and normalization
            h_o = self.norm_op(h_o + h_o_fused)
            h_m = self.norm_mch(h_m + h_m_fused)
            
            # 5. Projection
            h_o = self.op_proj(h_o)
            h_m = self.mch_proj(h_m)
            
            # 6. Dropout
            h_o = self.dropout(h_o)
            h_m = self.dropout(h_m)
        
        return h_m, h_o
    

class PLAN(nn.Module):
    """
    PLAN: Replaces HGAN by substituting the encoder
    All other components (actor, critic, PPO) remain exactly the same
    """
    def __init__(self, d_machine_raw, d_operation_raw, d_arc_raw, d_model, d_hidden, num_layers, num_head, d_kv,
                 dropout=0.1, device='cpu', cat=True, proj=False):
        super(PLAN, self).__init__()
        
        self.num_layers = num_layers
        self.d_machine_raw = d_machine_raw
        self.d_operation_raw = d_operation_raw
        self.d_arc_raw = d_arc_raw
        self.d_hidden = d_hidden
        self.device = device
        self.cat = cat
        self.proj = proj

        if self.cat:
            self.w_trans_o = nn.Linear(d_operation_raw * d_model, d_model)
            self.w_trans_m = nn.Linear(d_machine_raw * d_model, d_model)
            self.w_trans_a = nn.Linear(d_arc_raw * d_model, d_model)
            
            nn.init.xavier_uniform_(self.w_trans_m.weight)
            nn.init.xavier_uniform_(self.w_trans_o.weight)
            nn.init.xavier_uniform_(self.w_trans_a.weight)
            nn.init.constant_(self.w_trans_o.bias, 0)
            nn.init.constant_(self.w_trans_m.bias, 0)
            nn.init.constant_(self.w_trans_a.bias, 0)
        
        if self.proj:
            self.m_proj = nn.Linear(d_model, d_model)
            nn.init.xavier_uniform_(self.m_proj.weight)
            nn.init.constant_(self.m_proj.bias, 0)
            self.o_proj = nn.Linear(d_model, d_model)
            nn.init.xavier_uniform_(self.o_proj.weight)
            nn.init.constant_(self.o_proj.bias, 0)
        
        # REPLACE ENCODER WITH PLAN 
        self.encoder = PLANEncoder(d_model, d_hidden, num_layers, num_head, dropout)
        
        self.w_o = nn.Linear(d_model, d_model)
        self.w_m = nn.Linear(d_model, d_model)
        nn.init.xavier_uniform_(self.w_o.weight)
        nn.init.xavier_uniform_(self.w_m.weight)
        nn.init.constant_(self.w_o.bias, 0)
        nn.init.constant_(self.w_m.bias, 0)
        self.flat = nn.Flatten()
        
        self.dropout = nn.Dropout(dropout)
        
        self.bn1 = nn.BatchNorm1d(d_machine_raw)
        self.bn2 = nn.BatchNorm1d(d_operation_raw)
        self.bn3 = nn.BatchNorm1d(d_arc_raw)
   
        mlp0 = nn.Linear(d_model * 2, d_hidden)
        mlp1 = nn.Linear(d_hidden, 1)
        nn.init.xavier_uniform_(mlp0.weight)
        nn.init.xavier_uniform_(mlp1.weight)
        nn.init.constant_(mlp0.bias, 0)
        nn.init.constant_(mlp1.bias, 0)
        self.evaluate_mlp = nn.Sequential(
            mlp0,
            nn.GELU(),
            nn.Dropout(dropout),
            mlp1,
            # nn.Dropout(dropout),
        )
        
        self.operation_embedding = nn.Embedding(d_operation_raw, d_model)
        self.machine_embedding = nn.Embedding(d_machine_raw, d_model)
        self.arc_embedding = nn.Embedding(d_arc_raw, d_model)
    
   
    def normalize_raw_feature(self, state):
        """Exactly the same as HGAN"""
        w_o = F.sigmoid(torch.cat([self.bn2(feature).unsqueeze(0) for feature in state.operation_raw_feature], dim=0))
        w_m = F.sigmoid(torch.cat([self.bn1(feature).unsqueeze(0) for feature in state.machine_raw_feature], dim=0))
        _, num1, num2, dim = state.arc_raw_feature.size()
        w_arc = F.sigmoid(torch.cat([self.bn3(feature.view(-1, dim)).view(num1, num2, dim).unsqueeze(0) for feature in
                                     state.arc_raw_feature], dim=0))
        
        if self.cat:
            h_o = w_o.unsqueeze(-1) * self.operation_embedding.weight
            h_o = self.dropout(self.w_trans_o(h_o.view(*h_o.shape[:-2], -1)))
            h_m = w_m.unsqueeze(-1) * self.machine_embedding.weight
            h_m = self.dropout(self.w_trans_m(h_m.view(*h_m.shape[:-2], -1)))
            h_arc = w_arc.unsqueeze(-1) * self.arc_embedding.weight
            h_arc = self.dropout(self.w_trans_a(h_arc.view(*h_arc.shape[:-2], -1)))
        else:
            h_o = w_o @ self.operation_embedding.weight
            h_m = w_m @ self.machine_embedding.weight
            h_arc = w_arc @ self.arc_embedding.weight
        
        return h_o, h_m, h_arc
    
    def encode(self, state: State):
        # Only change: PLANEncoder instead of HGT layers
        h_o, h_m, h_arc = self.normalize_raw_feature(state)
        h_m, h_o = self.encoder(h_o, h_m, h_arc, state)
        
        return h_m, h_o
    
    def get_prop(self, state: State):
        h_m, h_o = self.encode(state)
        action_mask, runnable_cases = state.get_action_mask()
        h_m_ = self.w_m(h_m)
        h_o_ = self.w_o(h_o)
        x = h_m_.bmm(h_o_.transpose(-1, -2))
        x = x - x.max(dim=-1, keepdim=True)[0]
        x[action_mask == 0] = float('-inf')
        prop = F.softmax(self.flat(x), dim=-1)
        return prop, runnable_cases, h_o, h_m
    
    def forward(self, state: State, sample=True):
        prop, runnable_cases, _, _ = self.get_prop(state)
        num_operation_max = state.mask_operation.size(-1)
        action_indexes = torch.zeros(runnable_cases.size(0), dtype=torch.long).to(self.device)
        action_prop = torch.zeros(runnable_cases.size(0), dtype=torch.float).to(self.device)
        if sample:
            distribution = Categorical(prop[runnable_cases.squeeze()].squeeze())
            action_indexes[runnable_cases.squeeze()] = distribution.sample()
            action_prop[runnable_cases.squeeze()] = distribution.log_prob(action_indexes[runnable_cases.squeeze()])
        else:
            prop = prop[runnable_cases.squeeze()]
            action_indexes[runnable_cases.squeeze()] = prop.argmax(dim=-1)
            action_prop[runnable_cases.squeeze()] = prop[torch.arange(prop.size(0)).to(self.device), action_indexes[
                runnable_cases.squeeze()]]
        action_indexes[~runnable_cases.squeeze()] = 0
        actions = Action(action_prop, runnable_cases, num_operation_max, action_indexes)
        return prop, actions
    
    def evaluate(self, state: State, actions: torch.Tensor):
        prop, _, h_o, h_m = self.get_prop(state)
        if self.proj:
            h_o = self.dropout(self.o_proj(h_o))
            h_m = self.dropout(self.m_proj(h_m))
        
        operation_mask = (~state.mask_operation_finished * state.mask_operation).transpose(-1, -2)
        h_o = torch.where(operation_mask, h_o, torch.zeros_like(h_o).to(self.device))
        pooled_ho = h_o.sum(dim=1) / operation_mask.sum(dim=1).float()
        pooled_hm = h_m.mean(dim=1)
        h_global = torch.cat([pooled_ho, pooled_hm], dim=-1)
        
        values = self.evaluate_mlp(h_global)

        # get action prop
        distribution = Categorical(prop.squeeze())
        return distribution.log_prob(actions), values, distribution.entropy()