import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

def matrix_cosine_similarity(A, B):
    return torch.sum(A * B) / (torch.norm(A, p='fro') * torch.norm(B, p='fro'))

files = [
    "EVA02_CLIP_L_psz14_s4B.pt",
    "EVA02_CLIP_L_psz14_s4B.pt.1"
]

for file in files:
    try:
        checkpoint = torch.load(file, map_location="cpu", weights_only=False)
        print(f"Datatype of checkpoint: {type(checkpoint)}")
        print(f"Length of checkpoint: {len(checkpoint)}")

    except Exception as e:
        print(f"{file} FAILED\n")
        print(e)

# Inspecting the Keys
# print("\nKeys in checkpoint (dictionary):")
        
# for key in checkpoint.keys():
#     print(key)


""" 
    Analysing cosine similarity between Q, K and V for all attention blocks (visual)

    Approach 1 (MatSim): Use Frobenius norm to calculate cosine similarities
    Approach 2 (FlatSim): Flatten the matrices to calculate cosine similarities
    Approach 3 (RowSim): Mean of Row-wise cosine similarities 
    Approach 4 (ColSim): Mean of Column-wise cosine similarities 
"""

# print("\nCosine Similarity between Q, K and V for all Attention Blocks (Visual)\n")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

N_ATTN_VISUAL_BLOCKS = 24

Visual_QK = {"MatSim" : [], "FlatSim" : [], "RowSim" : [], "ColSim" : []}
Visual_KV = {"MatSim" : [], "FlatSim" : [], "RowSim" : [], "ColSim" : []}
Visual_QV = {"MatSim" : [], "FlatSim" : [], "RowSim" : [], "ColSim" : []}

Text_QK = {"MatSim" : [], "FlatSim" : [], "RowSim" : [], "ColSim" : []}
Text_KV = {"MatSim" : [], "FlatSim" : [], "RowSim" : [], "ColSim" : []}
Text_QV = {"MatSim" : [], "FlatSim" : [], "RowSim" : [], "ColSim" : []}


for block in range(N_ATTN_VISUAL_BLOCKS):
    Q_Key = 'visual.blocks.' + str(block) + '.attn.q_proj.weight'
    K_Key = 'visual.blocks.' + str(block) + '.attn.k_proj.weight'
    V_Key = 'visual.blocks.' + str(block) + '.attn.v_proj.weight'

    q_proj_weight = checkpoint[Q_Key]
    k_proj_weight = checkpoint[K_Key]
    v_proj_weight = checkpoint[V_Key]

    q_proj_weight = q_proj_weight.to(device)
    k_proj_weight = k_proj_weight.to(device)
    v_proj_weight = v_proj_weight.to(device)


    QK_sim = matrix_cosine_similarity(q_proj_weight, k_proj_weight)
    KV_sim = matrix_cosine_similarity(k_proj_weight, v_proj_weight)
    QV_sim = matrix_cosine_similarity(q_proj_weight, v_proj_weight)

    Visual_QK["MatSim"].append(QK_sim.item())
    Visual_KV["MatSim"].append(KV_sim.item())
    Visual_QV["MatSim"].append(QV_sim.item())

    q_flat = q_proj_weight.flatten()
    k_flat = k_proj_weight.flatten()
    v_flat = v_proj_weight.flatten()

    QK_sim = F.cosine_similarity(q_flat, k_flat, dim=0)
    KV_sim = F.cosine_similarity(k_flat, v_flat, dim=0)
    QV_sim = F.cosine_similarity(q_flat, v_flat, dim=0)

    Visual_QK["FlatSim"].append(QK_sim.item())
    Visual_KV["FlatSim"].append(KV_sim.item())
    Visual_QV["FlatSim"].append(QV_sim.item())

    QK_sim = F.cosine_similarity(q_proj_weight, k_proj_weight, dim=1).mean()
    KV_sim = F.cosine_similarity(k_proj_weight, v_proj_weight, dim=1).mean()
    QV_sim = F.cosine_similarity(q_proj_weight, v_proj_weight, dim=1).mean()

    Visual_QK["RowSim"].append(QK_sim.item())
    Visual_KV["RowSim"].append(KV_sim.item())
    Visual_QV["RowSim"].append(QV_sim.item())        

    QK_sim = F.cosine_similarity(q_proj_weight, k_proj_weight, dim=0).mean()
    KV_sim = F.cosine_similarity(k_proj_weight, v_proj_weight, dim=0).mean()
    QV_sim = F.cosine_similarity(q_proj_weight, v_proj_weight, dim=0).mean()

    Visual_QK["ColSim"].append(QK_sim.item())
    Visual_KV["ColSim"].append(KV_sim.item())
    Visual_QV["ColSim"].append(QV_sim.item())       


# print("\n\nCosine Similarity between Q, K and V for all Attention Blocks (Text)\n")


N_ATTN_TEXT_BLOCKS = 12

for block in range(N_ATTN_TEXT_BLOCKS):
    W_Key = 'text.transformer.resblocks.' + str(block)+'.attn.in_proj_weight'

    W = checkpoint[W_Key]
    
    q_proj_weight, k_proj_weight, v_proj_weight = torch.chunk(W, chunks=3, dim=0)

    q_proj_weight = q_proj_weight.to(device)
    k_proj_weight = k_proj_weight.to(device)
    v_proj_weight = v_proj_weight.to(device)

    QK_sim = matrix_cosine_similarity(q_proj_weight, k_proj_weight)
    KV_sim = matrix_cosine_similarity(k_proj_weight, v_proj_weight)
    QV_sim = matrix_cosine_similarity(q_proj_weight, v_proj_weight)
    
    Text_QK["MatSim"].append(QK_sim.item())
    Text_KV["MatSim"].append(KV_sim.item())
    Text_QV["MatSim"].append(QV_sim.item())
    
    q_flat = q_proj_weight.flatten()
    k_flat = k_proj_weight.flatten()
    v_flat = v_proj_weight.flatten()
    
    QK_sim = F.cosine_similarity(q_flat, k_flat, dim=0)
    KV_sim = F.cosine_similarity(k_flat, v_flat, dim=0)
    QV_sim = F.cosine_similarity(q_flat, v_flat, dim=0)
        
    Text_QK["FlatSim"].append(QK_sim.item())
    Text_KV["FlatSim"].append(KV_sim.item())
    Text_QV["FlatSim"].append(QV_sim.item())
    
    QK_sim = F.cosine_similarity(q_proj_weight, k_proj_weight, dim=1).mean()
    KV_sim = F.cosine_similarity(k_proj_weight, v_proj_weight, dim=1).mean()
    QV_sim = F.cosine_similarity(q_proj_weight, v_proj_weight, dim=1).mean()
            
    Text_QK["RowSim"].append(QK_sim.item())
    Text_KV["RowSim"].append(KV_sim.item())
    Text_QV["RowSim"].append(QV_sim.item())
    
    QK_sim = F.cosine_similarity(q_proj_weight, k_proj_weight, dim=0).mean()
    KV_sim = F.cosine_similarity(k_proj_weight, v_proj_weight, dim=0).mean()
    QV_sim = F.cosine_similarity(q_proj_weight, v_proj_weight, dim=0).mean()
                
    Text_QK["ColSim"].append(QK_sim.item())
    Text_KV["ColSim"].append(KV_sim.item())
    Text_QV["ColSim"].append(QV_sim.item())
    
VisualBlocks = [i for i in range(N_ATTN_VISUAL_BLOCKS)]
TextBlocks = [i for i in range(N_ATTN_TEXT_BLOCKS)]

fig, axs = plt.subplots(2, 3, figsize=(16, 9))

axs[0][0].plot(VisualBlocks, Visual_QK["MatSim"], label="MatSim")
axs[0][0].plot(VisualBlocks, Visual_QK["FlatSim"], label="FlatSim")
axs[0][0].plot(VisualBlocks, Visual_QK["RowSim"], label="RowSim")
axs[0][0].plot(VisualBlocks, Visual_QK["ColSim"], label="ColSim")
axs[0][0].set_title("QK Similarities in Visual Blocks")
axs[0][0].legend()

axs[0][1].plot(VisualBlocks, Visual_KV["MatSim"], label="MatSim")
axs[0][1].plot(VisualBlocks, Visual_KV["FlatSim"], label="FlatSim")
axs[0][1].plot(VisualBlocks, Visual_KV["RowSim"], label="RowSim")
axs[0][1].plot(VisualBlocks, Visual_KV["ColSim"], label="ColSim")
axs[0][1].set_title("KV Similarities in Visual Blocks")
axs[0][1].legend()

axs[0][2].plot(VisualBlocks, Visual_QV["MatSim"], label="MatSim")
axs[0][2].plot(VisualBlocks, Visual_QV["FlatSim"], label="FlatSim")
axs[0][2].plot(VisualBlocks, Visual_QV["RowSim"], label="RowSim")
axs[0][2].plot(VisualBlocks, Visual_QV["ColSim"], label="ColSim")
axs[0][2].set_title("QV Similarities in Visual Blocks")
axs[0][2].legend()

axs[1][0].plot(TextBlocks, Text_QK["MatSim"], label="MatSim")
axs[1][0].plot(TextBlocks, Text_QK["FlatSim"], label="FlatSim")
axs[1][0].plot(TextBlocks, Text_QK["RowSim"], label="RowSim")
axs[1][0].plot(TextBlocks, Text_QK["ColSim"], label="ColSim")
axs[1][0].set_title("QK Similarities in Text Blocks")
axs[1][0].legend()

axs[1][1].plot(TextBlocks, Text_KV["MatSim"], label="MatSim")
axs[1][1].plot(TextBlocks, Text_KV["FlatSim"], label="FlatSim")
axs[1][1].plot(TextBlocks, Text_KV["RowSim"], label="RowSim")
axs[1][1].plot(TextBlocks, Text_KV["ColSim"], label="ColSim")
axs[1][1].set_title("KV Similarities in Text Blocks")
axs[1][1].legend()

axs[1][2].plot(TextBlocks, Text_QV["MatSim"], label="MatSim")
axs[1][2].plot(TextBlocks, Text_QV["FlatSim"], label="FlatSim")
axs[1][2].plot(TextBlocks, Text_QV["RowSim"], label="RowSim")
axs[1][2].plot(TextBlocks, Text_QV["ColSim"], label="ColSim")
axs[1][2].set_title("QV Similarities in Text Blocks")
axs[1][2].legend()

for ax in axs.flat:
    ax.set_xlabel("Attention Block Index")
    ax.set_ylabel("Cosine Similarity")
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("Attention_Weight_Similarities.png", dpi=300, bbox_inches="tight")
print("Plot saved successfully!")