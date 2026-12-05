from pair_a.q3_visualcues import Q3Config, ElementMasks
from pair_a import q2_confidence_phase2 as q2p
from shared.models import fit_mask
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px
from IPython.display import display
from tqdm.auto import tqdm

def calculate_gradcam(image, target_country, geo, cam):
    """Return a 2D Grad-CAM heatmap for an image."""
    
    # turn the image into an array and send it to the device that handles it
    x = geo.prepare([image]) # convert PIL images to input tensors
    x = x.to(geo.device, geo.dtype)
    
    # streetCLIP produces  score for each candidate country -> with this we can select which one
    target_idx = geo.labels.index(target_country)
    target = ClassifierOutputTarget(target_idx)
    
    heats = cam(input_tensor=x, targets=[target])
    heats = heats[0]  # removes the batch dimension
    
    return heats


def calculate_element_importance(heatmap, masks, crop_mode):
    """Calculate area share, heat share and extra heat
    for each visual element."""
    
    # heatmap -> 2D array of shape (244, 244)
    # masks ->  masks = {"road":  Boolean array, "vegetation":  Boolean array, "sky": Boolean array, "buildings": Boolean array, "text": ...,}
    # crop_mode -> cached segmentation refers to og dimensino -> so we need to crop masks
    
    area_share, heat_share, extra_heat = {}, {}, {}
    total_heat = heatmap.sum()
    for element, mask in masks.items():
        
        # first crop the masks to match the heatmap size
        cropped_mask = fit_mask(mask, crop_mode)


        # calculate area share, heat share and extra heat
        area_share[element] = cropped_mask.sum() / cropped_mask.size
        heat_share[element] = ( heatmap[cropped_mask].sum() / total_heat if total_heat > 0 else np.nan )        
        extra_heat[element] = heat_share[element] - area_share[element]
    
    return area_share, heat_share, extra_heat


def analyse_images(sample, dataset, element_masks, geo, cam):
    """Combine Grad-CAM and segmentation for every sampled
    image and return a DataFrame.
    
    sample - DataFrame of 12,154 selected images (that had already the segmentation run)
    dataset - OSV5MDataset object to load og images
    element_masks - Load cached segmentation masks
    geo - 	Prepare images and access candidate countries
    cam - Generate heatmaps
    """
    results = []
    for idx, row in tqdm(sample.iterrows(), total=len(sample)):
        
        # load the image and its segmentation masks
        image_id = row["id"]
        target_country = row["country_id"]
        image = dataset.get_image(image_id)
        segmentation_masks = element_masks.load(image_id)
        
        # run the heatmap calculation and teh importance calculation
        heatmap = calculate_gradcam(image, target_country, geo, cam)
        area_share, heat_share, extra_heat = calculate_element_importance(heatmap, segmentation_masks, crop_mode=geo.crop_mode)
        for mask_elements in area_share.keys():
            results.append({
                "id": image_id,
                "country_id": target_country,
                "correct": row["correct"],
                "element": mask_elements,
                "area_share": area_share[mask_elements],
                "heat_share": heat_share[mask_elements],
                "extra_heat": extra_heat[mask_elements]
            })
    return pd.DataFrame(results)
    

def aggregate_importance(results, average_type = "pooled"):
    """Calculate average importance per visual element."""
    # get a list of all mask segments
    mask_elements = results["element"].unique()
    aggregate_results = {}

    if average_type == "pooled":
        for mask in mask_elements:
            current_mask = results[results["element"] == mask]
            
            avg_area_share = current_mask["area_share"].mean()
            avg_heat_share = current_mask["heat_share"].mean()
            avg_extra_heat = current_mask["extra_heat"].mean()
            
            aggregate_results[mask] = {
                "avg_area_share": avg_area_share,
                "avg_heat_share": avg_heat_share,
                "avg_extra_heat": avg_extra_heat
            }
        
        return aggregate_results
    elif average_type == "macro":
        for mask in mask_elements:
            current_mask = results[results["element"] == mask]
            avg_per_country = current_mask.groupby("country_id").agg({
                "area_share": "mean",
                "heat_share": "mean",
                "extra_heat": "mean"
            }).reset_index()
            
            avg_macro = avg_per_country[
                ["area_share", "heat_share", "extra_heat"]
            ].mean()
            
            aggregate_results[mask] = {
                "avg_area_share": avg_macro["area_share"],
                "avg_heat_share": avg_macro["heat_share"],
                "avg_extra_heat": avg_macro["extra_heat"]
            }
        
        return aggregate_results
    
    else:
        raise ValueError("average_type must be either 'pooled' or 'macro'.")


def plot_importance(summary):
    """Visualize heat share, area share and extra heat."""

    df = pd.DataFrame.from_dict(summary, orient="index")
    df = df.sort_values("avg_heat_share", ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Area share vs. heat share
    df[["avg_area_share", "avg_heat_share"]].mul(100).plot.bar(
        ax=axes[0], color=["lightgray", "steelblue"]
    )

    axes[0].set_title("Area share vs. Grad-CAM heat share")
    axes[0].set_ylabel("Share (%)")
    axes[0].legend(["Area share", "Heat share"])

    # Extra heat
    extra = df["avg_extra_heat"].sort_values(ascending=False) * 100
    colors = ["seagreen" if v >= 0 else "indianred" for v in extra]

    extra.plot.bar(ax=axes[1], color=colors)

    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_title("Extra Grad-CAM heat per visual element")
    axes[1].set_ylabel("Extra heat (percentage points)")

    plt.tight_layout()
    plt.show()


def compare_masking_results(results, masking_results):
    """Compare Grad-CAM importance with Phase I masking effects."""

    # Match column names and image ID types
    masks = masking_results.rename(columns={"condition": "element"}).copy()
    results = results.copy()

    masks["id"] = masks["id"].astype(str)
    results["id"] = results["id"].astype(str)

    # Combine results for the same images and elements
    combined = results.merge(
        masks[["id", "element", "d_true_x"]],
        on=["id", "element"],
        how="inner"
    )

    # Positive value means masking the element hurts the model
    combined["masking_importance"] = -combined["d_true_x"]

    combined = combined.dropna(
        subset=["heat_share", "extra_heat", "masking_importance"]
    )

    # Aggregate per element
    comparison = combined.groupby("element").agg(
        n_images=("id", "nunique"),
        avg_heat_share=("heat_share", "mean"),
        avg_extra_heat=("extra_heat", "mean"),
        avg_masking_importance=("masking_importance", "mean")
    )

    # Compare the rankings
    display(comparison.round(4))

    print(comparison[
        ["avg_heat_share", "avg_extra_heat", "avg_masking_importance"]
    ].corr(method="spearman"))

    # Visualization
    fig = px.scatter(
        comparison.reset_index(),
        x="avg_extra_heat",
        y="avg_masking_importance",
        text="element",
        size="n_images",
        title="Grad-CAM importance vs. Phase I masking importance"
    )

    fig.update_traces(textposition="top center")
    fig.add_hline(y=0, line_dash="dash")
    fig.add_vline(x=0, line_dash="dash")
    fig.show()

    return comparison