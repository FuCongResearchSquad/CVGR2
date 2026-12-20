"""Original Amazon preprocessing stages used by the experimental pipeline."""

import json
import os
import html
import re
from pyspark.sql import functions as F
from pyspark.sql.functions import (col, size, when, lit, row_number, collect_list, element_at)
from pyspark.sql.window import Window


def run_preprocessing(raw_meta_path, interaction_csv_path, intermediate_dir_local,
                      dataset_dir_local, target_category, spark, processed_category_root,
                      *, catalog_only=False):
    meta_path = f"file://{intermediate_dir_local}/meta_{target_category}.jsonl"
    intermediate_dir = f"file://{intermediate_dir_local}"
    dataset_dir = f"file://{dataset_dir_local}"
    interaction_paths = f"file://{interaction_csv_path}"

    def list_to_str(l):
        if isinstance(l, list):
            return list_to_str(", ".join(l))
        else:
            return l

    def clean_text(raw_text):
        text = list_to_str(raw_text)
        text = html.unescape(text)
        text = text.strip()
        text = re.sub(r"<[^>]+>", "", text)
        text = re.sub(r"[\n\t]", " ", text)
        text = re.sub(r" +", " ", text)
        text = re.sub(r"[^\x00-\x7F]", " ", text)
        return text

    def feature_process(feature):
        sentence = ""
        if isinstance(feature, float):
            sentence += str(feature)
            sentence += "."
        elif len(feature) > 0 and isinstance(feature[0], list):
            for v1 in feature:
                for v in v1[1:]:
                    sentence += clean_text(v)
                    sentence += ", "
            sentence = sentence[:-2]
        elif isinstance(feature, list):
            for v1 in feature:
                sentence += clean_text(v1)
                sentence += ", "
        else:
            sentence = clean_text(feature)
        return sentence

    def jsonl_filter_fields():
        source_meta_path = raw_meta_path
        clean_meta_path = os.path.join(
            intermediate_dir_local, f"meta_{target_category}.jsonl"
        )
        fields_to_keep = ["parent_asin", "price", "store", "categories"]
        keys = set(["title", "price", "brand", "categories", "description"])
        dir_path = os.path.dirname(clean_meta_path)
        if not os.path.exists(dir_path):
            os.makedirs(dir_path)
        with open(source_meta_path, "r", encoding="utf-8") as f_in, open(
            clean_meta_path, "w", encoding="utf-8"
        ) as f_out:
            for line in f_in:
                item = json.loads(line)
                filtered = {field: item.get(field, None) for field in fields_to_keep}
                meta_text = ""
                if "title" in keys and item["title"] != "":
                    meta_text += (
                        f"This item is called '{feature_process(item['title'])}'. "
                    )
                if "price" in keys and item["price"] != None:
                    meta_text += f"It is priced at {feature_process(item['price'])} "

                if "store" in keys and item["store"] != "":
                    meta_text += f"It is sold by '{feature_process(item['store'])}'. "
                if "categories" in keys:
                    meta_text += f"It belongs to the categories of {feature_process(item['categories'])}. "
                if "description" in keys:
                    meta_text += f"The description of this item is: {feature_process(item['description'])}. "
                filtered["meta_text"] = meta_text
                f_out.write(json.dumps(filtered, ensure_ascii=False) + "\n")
        print(f"Filtered JSONL saved to {clean_meta_path}")

    ori_interaction_count = 0

    def filter_data():
        df_metadata = spark.read.json(meta_path)
        df_metadata = df_metadata.filter(
            (col("categories").isNotNull())
            & (size(col("categories")) > 1)
            & (col("store").isNotNull())
            & (col("store") != "")
        )

        df_metadata = df_metadata.select("parent_asin")

        interaction_df = (
            spark.read.option("header", "true")
            .csv(interaction_paths)
            .select("user_id", "parent_asin", "rating", "timestamp")
        )

        interaction_df = interaction_df.filter((col("parent_asin").isNotNull()))

        interaction_df = interaction_df.join(df_metadata, on="parent_asin", how="inner")

        interaction_number = (
            interaction_df.groupBy("user_id").count().filter(col("count") >= 4)
        )
        interaction_df = interaction_df.join(
            interaction_number, on="user_id", how="inner"
        )

        interaction_df = interaction_df.select(
            "user_id", "parent_asin", "rating", "timestamp"
        )
        interaction_df.write.mode("overwrite").parquet(
            f"{intermediate_dir}/filter_data/interaction_data"
        )

    def item_mapping(df):
        return (
            df.select("parent_asin")
            .distinct()
            .withColumn("item_id", row_number().over(Window.orderBy("parent_asin")))
        )

    def split_interaction_data():
        interaction_df = spark.read.parquet(
            f"{intermediate_dir}/filter_data/interaction_data"
        )

        interaction_length = interaction_df.groupBy("user_id").count().select("count")
        quantile_99 = interaction_length.approxQuantile("count", [0.99], 0.001)[0]

        win_desc_for_trunc = Window.partitionBy("user_id").orderBy(
            col("timestamp").desc()
        )
        interaction_df = interaction_df.withColumn(
            "row_num_desc", row_number().over(win_desc_for_trunc)
        )
        interaction_df = interaction_df.filter(col("row_num_desc") <= quantile_99).drop(
            "row_num_desc"
        )
        if catalog_only:
            # ReSID assigns IDs after truncation, before any split-specific filtering.
            item_mapping(interaction_df).write.parquet(f"{intermediate_dir}/item_id_mapping")
            return
        print(
            f"interaction count {interaction_df.count()},ori interaction count {ori_interaction_count}: {target_category}"
        )

        win_rank_desc = Window.partitionBy("user_id").orderBy(col("timestamp").desc())
        final_df = interaction_df.withColumn(
            "rank_desc", row_number().over(win_rank_desc)
        )

        final_df = final_df.withColumn(
            "dataset_type",
            when(col("rank_desc") == 1, lit(3))
            .when(col("rank_desc") == 2, lit(2))
            .otherwise(lit(1)),
        ).drop("rank_desc")

        train_items = (
            final_df.filter(col("dataset_type") == 1).select("parent_asin").distinct()
        )

        final_df = (
            final_df.join(
                train_items.withColumnRenamed("parent_asin", "train_item"),
                final_df["parent_asin"] == col("train_item"),
                how="left",
            )
            .withColumn(
                "dataset_type",
                when(
                    (col("dataset_type").isin([2, 3])) & col("train_item").isNull(),
                    lit(1),
                ).otherwise(col("dataset_type")),
            )
            .drop("train_item")
        )

        final_out = final_df.select(
            "user_id", "parent_asin", "rating", "timestamp", "dataset_type"
        )

        final_out.write.mode("overwrite").parquet(
            f"{intermediate_dir}/filter_data/split_interaction_data"
        )

        output_file = os.path.join(
            processed_category_root, f"{target_category}_feature_stats.json"
        )
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        if os.path.exists(output_file):
            with open(output_file, "r") as f:
                existing_data = json.load(f)
        else:
            existing_data = {}

        existing_data["99% quantile"] = quantile_99
        existing_data["split_result"] = {
            "train": final_out.filter(col("dataset_type") == 1).count(),
            "validation": final_out.filter(col("dataset_type") == 2).count(),
            "test": final_out.filter(col("dataset_type") == 3).count(),
            "total": final_out.count(),
        }

        with open(output_file, "w") as f:
            json.dump(existing_data, f, indent=4)

        print(f"99% quantile: {quantile_99}")
        print(f"split_result: {existing_data['split_result']}")

    def get_split_data():
        df = spark.read.parquet(
            f"{intermediate_dir}/filter_data/split_interaction_data"
        )
        user_ids = (
            df.select("user_id")
            .distinct()
            .withColumn("uid", row_number().over(Window.orderBy("user_id")))
        )
        df = df.join(user_ids, on="user_id", how="left")

        item_ids = item_mapping(df)
        df = df.join(item_ids, on="parent_asin", how="left")

        df = df.select("uid", "item_id", "timestamp", "dataset_type")
        df = df.withColumnRenamed("uid", "user_id")
        window_user_time = Window.partitionBy("user_id").orderBy("timestamp")
        df = df.withColumn(
            "full_history", collect_list("item_id").over(window_user_time)
        )

        df = df.withColumn(
            "history", F.slice(col("full_history"), 1, size(col("full_history")) - 1)
        )
        df = df.filter(size(col("history")) > 0)
        df = df.withColumnRenamed("item_id", "target")
        df = df.select("user_id", "target", "timestamp", "dataset_type", "history")
        df_train = df.filter(col("dataset_type") == 1).select(
            "user_id", "history", "target", "timestamp"
        )
        df_valid = df.filter(col("dataset_type") == 2).select(
            "user_id", "history", "target", "timestamp"
        )
        df_test = df.filter(col("dataset_type") == 3).select(
            "user_id", "history", "target", "timestamp"
        )

        user_ids.write.mode("overwrite").parquet(f"{intermediate_dir}/user_id_mapping")
        item_ids.write.mode("overwrite").parquet(f"{intermediate_dir}/item_id_mapping")
        df_train.write.mode("overwrite").parquet(f"{dataset_dir}/train")
        df_valid.write.mode("overwrite").parquet(f"{dataset_dir}/valid")
        df_test.write.mode("overwrite").parquet(f"{dataset_dir}/test")

    def process_metadata_feature():
        df_metadata = spark.read.json(meta_path)
        item_ids = spark.read.parquet(f"{intermediate_dir}/item_id_mapping")

        df_metadata = df_metadata.join(item_ids, on="parent_asin", how="inner")

        store = (
            df_metadata.select("store")
            .distinct()
            .withColumn("store_id", row_number().over(Window.orderBy("store")))
        )
        df_metadata = df_metadata.join(store, on="store", how="left")

        df_metadata = (
            df_metadata.withColumn("cate1", element_at(col("categories"), 2))
            .withColumn("cate2", element_at(col("categories"), 3))
            .withColumn("cate3", element_at(col("categories"), 4))
            .withColumn(
                "cate2",
                when(col("cate2").isNull(), col("cate1")).otherwise(col("cate2")),
            )
            .withColumn(
                "cate3",
                when(col("cate3").isNull(), col("cate2")).otherwise(col("cate3")),
            )
        )

        cate1_map = (
            df_metadata.select("cate1")
            .distinct()
            .withColumn("cate1_id", row_number().over(Window.orderBy("cate1")))
        )
        cate2_map = (
            df_metadata.select("cate2")
            .distinct()
            .withColumn("cate2_id", row_number().over(Window.orderBy("cate2")))
        )
        cate3_map = (
            df_metadata.select("cate3")
            .distinct()
            .withColumn("cate3_id", row_number().over(Window.orderBy("cate3")))
        )

        df_metadata = (
            df_metadata.join(cate1_map, on="cate1", how="left")
            .join(cate2_map, on="cate2", how="left")
            .join(cate3_map, on="cate3", how="left")
        )

        df_metadata = df_metadata.select(
            "item_id", "store_id", "cate1_id", "cate2_id", "cate3_id"
        )

        df_metadata.write.mode("overwrite").parquet(f"{dataset_dir}/item_feature")

        max_values = df_metadata.agg(
            F.max("item_id").alias("item_id"),
            F.max("store_id").alias("store_id"),
            F.max("cate1_id").alias("cate1_id"),
            F.max("cate2_id").alias("cate2_id"),
            F.max("cate3_id").alias("cate3_id"),
        ).collect()[0]

        columns = ["item_id", "store_id", "cate1_id", "cate2_id", "cate3_id"]
        explain_dict = [
            {"id_num": int(max_values[col] + 1), "col_index": idx, "name": col}
            for idx, col in enumerate(columns)
        ]

        item_feature_explain_path = os.path.join(
            dataset_dir_local, "item_feature_explain.json"
        )
        os.makedirs(os.path.dirname(item_feature_explain_path), exist_ok=True)
        with open(item_feature_explain_path, "w", encoding="utf-8") as f:
            json.dump(explain_dict, f, indent=4)


    jsonl_filter_fields()
    if interaction_csv_path is not None:
        filter_data()
        split_interaction_data()
    if not catalog_only:
        get_split_data()
    process_metadata_feature()
