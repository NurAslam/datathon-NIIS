"""
================================================================================
MAP PRESENTER
Handles interactive map generation with Folium
================================================================================
"""

import os
from typing import Optional
import geopandas as gpd
import folium
from folium.plugins import MarkerCluster
from folium.features import GeoJsonTooltip

from ..models import RDTRData, POIData, RankingResult
from ..config import Config


class MapPresenter:
    """Presenter for generating interactive maps."""

    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()

    def generate_investment_map(
        self,
        rdtr_data: RDTRData,
        poi_data: POIData,
        ranking_result: RankingResult
    ) -> str:
        """
        Generate interactive investment map.

        Args:
            rdtr_data: RDTR data with predictions
            poi_data: POI data
            ranking_result: Ranking results

        Returns:
            str: Path to saved HTML file
        """
        print("\n" + "=" * 80)
        print("SECTION 11 — INTERACTIVE MAP")
        print("=" * 80)

        # Create map GeoDataFrame
        gdf_map = rdtr_data.geodataframe.copy()

        # Add prediction results from centroid data
        if rdtr_data.centroid_dataframe is not None:
            gdf_cent = rdtr_data.centroid_dataframe

            for col in ["predicted_label", "pred_proba", "SKORTOTALL",
                        "SKOR_adjusted", "poi_bonus", "ranking_score",
                        "KDB_num", "KLB_num", "KDH_num", "KTB_num", "Luas_Ha"]:
                if col in gdf_cent.columns:
                    gdf_map[col] = gdf_cent[col].values

        # Convert to WGS84
        gdf_map_wgs = gdf_map.to_crs(epsg=4326)
        gdf_poi_wgs = poi_data.geodataframe.to_crs(epsg=4326)

        # Drop non-serializable columns and keep only needed ones
        cols_to_keep = ["NAMOBJ", "NAMZON", "KODZON", "geometry",
                        "predicted_label", "pred_proba", "SKORTOTALL",
                        "SKOR_adjusted", "poi_bonus", "ranking_score",
                        "KDB_num", "KLB_num", "KDH_num", "KTB_num", "Luas_Ha"]
        cols_to_keep = [c for c in cols_to_keep if c in gdf_map_wgs.columns]
        gdf_map_wgs = gdf_map_wgs[cols_to_keep].copy()

        # Convert numeric columns to float to ensure serializability
        for col in gdf_map_wgs.columns:
            if col != "geometry" and gdf_map_wgs[col].dtype != "object":
                gdf_map_wgs[col] = gdf_map_wgs[col].astype(float)

        # Center map on data (using bounds instead of centroid for geographic CRS)
        bounds = gdf_map_wgs.total_bounds
        center_lat = (bounds[1] + bounds[3]) / 2
        center_lon = (bounds[0] + bounds[2]) / 2

        m = folium.Map(
            location=[center_lat, center_lon],
            zoom_start=11,
            tiles="cartodbpositron"
        )

        # Color mapping
        cls_colors = {
            "rendah": self.config.COLORS["rendah"],
            "sedang": self.config.COLORS["sedang"],
            "tinggi": self.config.COLORS["tinggi"],
        }

        def style_function(feature):
            val = feature["properties"]["predicted_label"]
            prob = feature["properties"]["pred_proba"]
            return {
                "fillColor": cls_colors.get(val, "#999999"),
                "color": "#2c3e50",
                "weight": 0.5,
                "fillOpacity": min(0.3 + 0.6 * prob, 0.9)
            }

        # Add zones
        folium.GeoJson(
            gdf_map_wgs.to_json(),
            name="Zona Investasi",
            style_function=style_function,
            tooltip=GeoJsonTooltip(
                fields=["NAMOBJ", "NAMZON", "predicted_label", "pred_proba",
                        "SKOR_adjusted", "poi_bonus", "KDB_num", "KLB_num"],
                aliases=["Nama:", "Zona:", "Kelas:", "Conf:",
                         "SKOR Adj:", "POI Bonus:", "KDB(%):", "KLB:"],
                localize=True
            )
        ).add_to(m)

        # Add top 10 markers (get centroid via projected CRS)
        gdf_top10_proj = gdf_map_wgs.to_crs(epsg=32750).centroid.to_crs(epsg=4326)
        gdf_top10_wgs = gdf_map_wgs.nlargest(10, "ranking_score")
        for i, (_, row) in enumerate(gdf_top10_wgs.iterrows()):
            centroid = gdf_top10_proj.iloc[i]
            popup_html = self._create_marker_popup(row)
            folium.Marker(
                location=[centroid.y, centroid.x],
                popup=folium.Popup(popup_html, max_width=300),
                icon=folium.Icon(color="green", icon="star")
            ).add_to(m)

        # Add POI cluster
        poi_cluster = MarkerCluster(name="POI Points").add_to(m)
        for _, row in gdf_poi_wgs.iterrows():
            rating = row.get("rating", "N/A")
            folium.CircleMarker(
                location=[row.geometry.y, row.geometry.x],
                radius=3,
                color="#3498db",
                fill=True,
                fill_opacity=0.6,
                popup=f"<b>{row['name']}</b><br>Kategori: {row['kategori']}<br>Rating: {rating}"
            ).add_to(poi_cluster)

        # Add legend
        self._add_legend(m)

        # Add layer control
        folium.LayerControl().add_to(m)

        # Save map
        output_path = os.path.join(self.config.OUTPUT_DIR, "investment_map.html")
        m.save(output_path)
        print(f"  Saved: investment_map.html")

        return output_path

    def _create_marker_popup(self, row) -> str:
        """Create HTML popup content for a marker."""
        return f"""
        <b>{row.get('NAMOBJ', 'Unknown')}</b><br>
        Zona: {row.get('NAMZON', 'N/A')}<br>
        Kelas: <b>{row.get('predicted_label', 'N/A')}</b><br>
        Confidence: {row.get('pred_proba', 0):.1%}<br>
        SKOR Original: {row.get('SKORTOTALL', 0):.1f}<br>
        POI Bonus: +{row.get('poi_bonus', 0):.2f}<br>
        SKOR Adjusted: {row.get('SKOR_adjusted', 0):.1f}<br>
        <hr>
        <b>Regulasi Bangunan:</b><br>
        KDB: {row.get('KDB_num', 0):.0f}% | KLB: {row.get('KLB_num', 0):.2f}<br>
        KDH: {row.get('KDH_num', 0):.0f}% | KTB: {row.get('KTB_num', 0):.0f}%<br>
        Luas: {row.get('Luas_Ha', 0):.2f} Ha
        """

    def _add_legend(self, m: folium.Map):
        """Add legend to map."""
        legend_html = """
        <div style="position:fixed;bottom:20px;left:20px;z-index:9999;
        background:white;padding:12px 16px;border-radius:8px;
        border:1px solid #ccc;font-size:12px;line-height:1.8;">
        <b>Investment Potential</b><br>
        <i style="background:#27ae60;width:14px;height:14px;display:inline-block;border-radius:2px;"></i>&nbsp; Tinggi (High)<br>
        <i style="background:#f39c12;width:14px;height:14px;display:inline-block;border-radius:2px;"></i>&nbsp; Sedang (Medium)<br>
        <i style="background:#e74c3c;width:14px;height:14px;display:inline-block;border-radius:2px;"></i>&nbsp; Rendah (Low)<br>
        <i style="color:green;">&#9733;</i>&nbsp; Top 10 Locations<br>
        <i style="background:#3498db;width:14px;height:14px;display:inline-block;border-radius:50%;"></i>&nbsp; POI
        </div>
        """
        m.get_root().html.add_child(folium.Element(legend_html))