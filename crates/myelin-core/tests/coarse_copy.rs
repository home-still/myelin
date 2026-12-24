//! The coarse copy of the dense vectors (`store::qdrant`): a new collection is
//! made with it, and one that was made before gets it.
//!
//! ```text
//! cargo test -p myelin-core --features integration --test coarse_copy
//! ```

#![cfg(feature = "integration")]

mod common;

use common::{qdrant_config, scratch_store, ScratchGuard, DIM};
use myelin_core::store::qdrant::QdrantStore;
use qdrant_client::qdrant::quantization_config::Quantization;
use qdrant_client::qdrant::{
    CreateCollectionBuilder, Distance, Memory, TurboQuantBitSize, VectorParamsBuilder,
    VectorsConfigBuilder,
};
use uuid::Uuid;

async fn coarse_copy_of(store: &QdrantStore) -> Option<(TurboQuantBitSize, Memory)> {
    let info = store
        .client()
        .collection_info(store.collection())
        .await
        .expect("the collection is there");
    let config = info.result.expect("a result").config.expect("a config");
    match config.quantization_config?.quantization? {
        Quantization::Turboquant(copy) => Some((copy.bits(), copy.memory())),
        other => panic!("another copy than the one asked for: {other:?}"),
    }
}

#[tokio::test]
async fn a_new_collection_is_made_with_it() {
    let (store, _guard) = scratch_store("coarse_new").await;
    assert_eq!(
        coarse_copy_of(&store).await,
        Some((TurboQuantBitSize::Bits4, Memory::Pinned))
    );
}

#[tokio::test]
async fn a_collection_made_before_gets_it() {
    let name = format!("myelin_test_coarse_old_{}", Uuid::new_v4().simple());
    let _guard = ScratchGuard(name.clone());
    let store = QdrantStore::with_collection(&qdrant_config(), &name).expect("store");
    let mut vectors = VectorsConfigBuilder::default();
    vectors.add_named_vector_params("dense", VectorParamsBuilder::new(DIM, Distance::Cosine));
    store
        .client()
        .create_collection(CreateCollectionBuilder::new(&name).vectors_config(vectors))
        .await
        .expect("a collection as they were made");
    assert_eq!(coarse_copy_of(&store).await, None);

    store.ensure_collection(DIM, false).await.expect("ensure");
    assert_eq!(
        coarse_copy_of(&store).await,
        Some((TurboQuantBitSize::Bits4, Memory::Pinned))
    );
}
