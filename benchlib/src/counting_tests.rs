use super::counting::{classify, ArtifactClass};

#[test]
fn classifies_current_artifact_keys() {
    assert_eq!(
        classify("ns/segments/seg/cluster_0.bin"),
        ArtifactClass::Cluster
    );
    assert_eq!(
        classify("ns/segments/seg/attrs_0.bin"),
        ArtifactClass::Attrs
    );
    assert_eq!(
        classify("ns/segments/seg/centroids.bin"),
        ArtifactClass::Centroids
    );
    assert_eq!(
        classify("ns/segments/seg/bootstrap.bin"),
        ArtifactClass::Bootstrap
    );
    assert_eq!(
        classify("ns/segments/seg/coarse_sketch.bin"),
        ArtifactClass::Sketch
    );
    assert_eq!(classify("ns/wal/01ABC.wal"), ArtifactClass::Wal);
    assert_eq!(classify("ns/manifest.json"), ArtifactClass::Manifest);
}
